use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::windows::io::AsRawHandle;
use windows_sys::Win32::System::Diagnostics::Debug::{
    MiniDumpNormal, MiniDumpWriteDump, SetUnhandledExceptionFilter, EXCEPTION_POINTERS,
    MINIDUMP_EXCEPTION_INFORMATION,
};
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleFileNameW, GetModuleHandleExW, GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
};
use windows_sys::Win32::System::Registry::{
    RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RRF_RT_REG_SZ,
};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId,
};

fn registry_string(key: &str, name: &str) -> Option<String> {
    let key: Vec<_> = key.encode_utf16().chain([0]).collect();
    let name: Vec<_> = name.encode_utf16().chain([0]).collect();
    let mut value = [0u16; 256];
    let mut bytes = std::mem::size_of_val(&value) as u32;
    // SAFETY: all strings are terminated and the buffer size is provided in bytes.
    let result = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            value.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    (result == 0).then(|| {
        String::from_utf16_lossy(
            &value[..value.iter().position(|&c| c == 0).unwrap_or(value.len())],
        )
        .trim()
        .to_owned()
    })
}

fn registry_u32(key: &str, name: &str) -> Option<u32> {
    let key: Vec<_> = key.encode_utf16().chain([0]).collect();
    let name: Vec<_> = name.encode_utf16().chain([0]).collect();
    let mut value = 0u32;
    let mut bytes = std::mem::size_of_val(&value) as u32;
    let result = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&mut value as *mut u32).cast(),
            &mut bytes,
        )
    };
    (result == 0).then_some(value)
}

pub(super) fn log_system_info() {
    let key = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion";
    let edition = registry_string(key, "EditionID").unwrap_or_else(|| "unknown".into());
    let version = registry_string(key, "DisplayVersion").unwrap_or_else(|| "unknown".into());
    let build = registry_string(key, "CurrentBuildNumber").unwrap_or_else(|| "unknown".into());
    log::info!(
        "OS: Windows; edition={edition}; version={version}; build={build}.{}; architecture={}",
        registry_u32(key, "UBR").unwrap_or(0),
        std::env::consts::ARCH
    );
    log::info!("CPU: {}", cpu_name());
    let mut memory = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    if unsafe { GlobalMemoryStatusEx(&mut memory) } != 0 {
        log::info!(
            "RAM: total={} MiB; available={} MiB; load={}%; available virtual={} MiB",
            memory.ullTotalPhys / (1024 * 1024),
            memory.ullAvailPhys / (1024 * 1024),
            memory.dwMemoryLoad,
            memory.ullAvailVirtual / (1024 * 1024)
        );
    } else {
        log::warn!("RAM: unavailable: {}", std::io::Error::last_os_error());
    }
}

pub(super) fn cpu_name() -> String {
    registry_string(
        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        "ProcessorNameString",
    )
    .or_else(|| std::env::var("PROCESSOR_IDENTIFIER").ok())
    .unwrap_or_else(|| "Unknown CPU".into())
}

pub(super) fn install_exception_handler() {
    unsafe {
        SetUnhandledExceptionFilter(Some(unhandled_exception));
    }
}

unsafe extern "system" fn unhandled_exception(exception: *const EXCEPTION_POINTERS) -> i32 {
    if let Some(path) = super::LOG_PATH.get() {
        // This bypasses logger locks. In-process crash collection is best effort:
        // stack/heap corruption or fail-fast termination can prevent this handler.
        if let Ok(mut report) = OpenOptions::new().append(true).open(path) {
            if !exception.is_null() && !(*exception).ExceptionRecord.is_null() {
                let record = &*(*exception).ExceptionRecord;
                let _ = writeln!(
                    report,
                    "\n=== NATIVE EXCEPTION | {} ===\ncode=0x{:08x}; address={:p}; thread={} ({})",
                    super::build_id(),
                    record.ExceptionCode as u32,
                    record.ExceptionAddress,
                    GetCurrentThreadId(),
                    std::thread::current().name().unwrap_or("unnamed")
                );
                // Access violation: parameter 0 is 0 read / 1 write / 8 execute, 1 the target address.
                if record.NumberParameters >= 2 {
                    let _ = writeln!(
                        report,
                        "access={}; target=0x{:x}; faulting module: {}",
                        record.ExceptionInformation[0],
                        record.ExceptionInformation[1],
                        module_at(record.ExceptionAddress)
                    );
                }
            }
            let _ = writeln!(report, "{}", crate::hardware::crash_memory_report());
            let _ = report.flush();
            let dump_path = path.with_extension("dmp");
            if let Ok(dump) = File::create(&dump_path) {
                let info = MINIDUMP_EXCEPTION_INFORMATION {
                    ThreadId: GetCurrentThreadId(),
                    ExceptionPointers: exception.cast_mut(),
                    ClientPointers: 0,
                };
                let ok = MiniDumpWriteDump(
                    GetCurrentProcess(),
                    GetCurrentProcessId(),
                    dump.as_raw_handle(),
                    MiniDumpNormal,
                    &info,
                    std::ptr::null(),
                    std::ptr::null(),
                );
                if ok != 0 {
                    let _ = writeln!(report, "minidump: {}", dump_path.display());
                } else {
                    let _ = writeln!(
                        report,
                        "minidump failed: {}",
                        std::io::Error::last_os_error()
                    );
                }
            } else {
                let _ = writeln!(report, "could not create minidump: {}", dump_path.display());
            }
            let _ = report.flush();
        }
    }
    // Continue normal Windows crash handling; never resume execution after a fault.
    0
}

/// `module+offset` for an address, so the log names the faulting DLL without a debugger.
unsafe fn module_at(address: *mut core::ffi::c_void) -> String {
    let mut module = std::ptr::null_mut();
    let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if GetModuleHandleExW(flags, address.cast(), &mut module) == 0 || module.is_null() {
        return "unknown".into();
    }
    let mut name = [0u16; 260];
    let length = GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) as usize;
    let name = String::from_utf16_lossy(&name[..length.min(name.len())]);
    format!("{name}+0x{:x}", address as usize - module as usize)
}
