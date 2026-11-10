use std::time::Duration;

use windows_sys::Win32::Foundation::FILETIME;
use windows_sys::Win32::System::Performance::*;
use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::{
    ALL_PROCESSOR_GROUPS, GetActiveProcessorCount, GetCurrentProcess, GetProcessTimes, GetSystemTimes,
};

use super::{percentage, SystemCpuTimes, SystemMemory};

// PDH format flags from pdh.h, absent from windows-sys.
const PDH_FMT_NOSCALE: u32 = 0x0000_1000;
const PDH_FMT_NOCAP100: u32 = 0x0000_8000;

fn ticks(time: FILETIME) -> u64 {
    (u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime)
}

pub(super) fn logical_cpu_count() -> usize {
    // SAFETY: ALL_PROCESSOR_GROUPS is a valid group selector.
    (unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) }) as usize
}

pub(super) fn process_cpu_time() -> Option<Duration> {
    let (mut creation, mut exit, mut process_kernel, mut process_user) = (
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
    );
    // SAFETY: all output pointers refer to writable FILETIMEs; the pseudo handle is valid.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut creation,
            &mut exit,
            &mut process_kernel,
            &mut process_user,
        )
    };
    if ok == 0 {
        return None;
    }
    // The process times sum all threads and use 100-nanosecond units.
    Some(Duration::from_micros((ticks(process_kernel) + ticks(process_user)) / 10))
}

pub(super) fn system_cpu_times() -> Option<SystemCpuTimes> {
    let (mut idle, mut kernel, mut user) = (
        FILETIME::default(),
        FILETIME::default(),
        FILETIME::default(),
    );
    // SAFETY: all output pointers refer to writable FILETIMEs.
    if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
        return None;
    }
    // Windows kernel time includes idle time.
    Some(SystemCpuTimes {
        total: ticks(kernel) + ticks(user),
        idle: ticks(idle),
    })
}

pub(super) fn process_memory() -> Option<u64> {
    let mut counters = PROCESS_MEMORY_COUNTERS::default();
    let size = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    counters.cb = size;
    // SAFETY: the pseudo handle is valid and counters points to a correctly sized output.
    (unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) } != 0)
        .then_some(counters.WorkingSetSize as u64)
}

pub(super) fn system_memory() -> Option<SystemMemory> {
    let mut status = windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: status is correctly sized and dwLength is set.
    (unsafe { windows_sys::Win32::System::SystemInformation::GlobalMemoryStatusEx(&mut status) } != 0)
        .then_some(SystemMemory { total_bytes: status.ullTotalPhys, available_bytes: status.ullAvailPhys })
}

/// A query belongs only to the telemetry worker. Closing it also releases its counters.
pub(super) struct GpuCounter {
    query: PDH_HQUERY,
    counter: PDH_HCOUNTER,
}

impl GpuCounter {
    pub fn load() -> Option<Self> {
        Self::new(&format!(r"\GPU Engine(pid_{}_*)\Utilization Percentage", std::process::id()))
    }

    pub fn memory() -> Option<Self> {
        Self::new(&format!(r"\GPU Process Memory(pid_{}_*)\Dedicated Usage", std::process::id()))
    }

    pub fn shared_memory() -> Option<Self> {
        Self::new(&format!(r"\GPU Process Memory(pid_{}_*)\Shared Usage", std::process::id()))
    }

    fn new(counter_path: &str) -> Option<Self> {
        let mut query = std::ptr::null_mut();
        // SAFETY: a null data source means live counters; query is a writable handle.
        let status = unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut query) };
        if status != 0 {
            log::debug!("GPU counter open: 0x{status:08x}");
            return None;
        }
        let mut result = Self {
            query,
            counter: std::ptr::null_mut(),
        };
        let path: Vec<u16> = counter_path.encode_utf16().chain([0]).collect();
        // English names work on localized Windows too. The wildcard follows new GPU engines.
        // SAFETY: the UTF-16 path is terminated and the query lives until Drop.
        let status = unsafe { PdhAddEnglishCounterW(query, path.as_ptr(), 0, &mut result.counter) };
        if status != 0 {
            log::debug!("GPU counter add: 0x{status:08x}");
            return None;
        }
        // Rates need two samples. The first sample establishes the baseline only.
        unsafe {
            PdhCollectQueryData(query);
        }
        Some(result)
    }

    pub fn sample_load(&mut self) -> Option<f32> {
        busiest_engine(self.sample()?.into_iter())
    }

    pub fn sample_memory(&mut self) -> Option<u64> {
        let values = self.sample()?;
        sum_memory(values.into_iter())
    }

    fn sample(&mut self) -> Option<Vec<f64>> {
        // SAFETY: the query and counter are owned by this thread and remain open.
        let status = unsafe { PdhCollectQueryData(self.query) };
        if status != 0 {
            log::debug!("GPU counter collect: 0x{status:08x}");
            return None;
        }
        let (mut bytes, mut count) = (0, 0);
        let status = unsafe {
            PdhGetFormattedCounterArrayW(
                self.counter,
                PDH_FMT_DOUBLE | PDH_FMT_NOCAP100 | PDH_FMT_NOSCALE,
                &mut bytes,
                &mut count,
                std::ptr::null_mut(),
            )
        };
        if status != PDH_MORE_DATA {
            log::debug!("GPU counter array size: 0x{status:08x}");
            return None;
        }
        // The array and its strings share a byte buffer. u64 storage gives both the required
        // eight-byte alignment and enough space for the trailing UTF-16 instance names.
        for _ in 0..3 {
            let mut buffer = vec![0u64; (bytes as usize).div_ceil(8)];
            let capacity = buffer.len() * 8;
            let items = buffer.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
            let status = unsafe {
                PdhGetFormattedCounterArrayW(
                    self.counter,
                    PDH_FMT_DOUBLE | PDH_FMT_NOCAP100 | PDH_FMT_NOSCALE,
                    &mut bytes,
                    &mut count,
                    items,
                )
            };
            if status == PDH_MORE_DATA {
                continue;
            } // Engines can appear between calls.
            if status != 0
                || count as usize > capacity / std::mem::size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>()
            {
                return None;
            }
            // SAFETY: PDH succeeded, count fits the aligned allocation, and the allocation
            // remains alive while the array is read. PDH_FMT_DOUBLE selects doubleValue.
            let values = unsafe { std::slice::from_raw_parts(items, count as usize) };
            return Some(values.iter().filter_map(|item| {
                matches!(
                    item.FmtValue.CStatus,
                    PDH_CSTATUS_VALID_DATA | PDH_CSTATUS_NEW_DATA
                )
                .then(|| unsafe { item.FmtValue.Anonymous.doubleValue })
            }).collect());
        }
        None
    }
}

fn busiest_engine(values: impl Iterator<Item = f64>) -> Option<f32> {
    // Parallel engines must not be added: their summed percentage can exceed 100%.
    values.filter_map(percentage).reduce(f32::max)
}

fn sum_memory(values: impl Iterator<Item = f64>) -> Option<u64> {
    let mut total = 0u64;
    let mut found = false;
    for value in values {
        if !value.is_finite() || value < 0.0 || value >= u64::MAX as f64 {
            return None;
        }
        total = total.checked_add(value as u64)?;
        found = true;
    }
    found.then_some(total)
}

impl Drop for GpuCounter {
    fn drop(&mut self) {
        // SAFETY: this query was successfully opened and is closed exactly once.
        unsafe {
            PdhCloseQuery(self.query);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_memory_sums_process_instances_and_preserves_missing_data() {
        assert_eq!(sum_memory([1024.0, 2048.0].into_iter()), Some(3072));
        assert_eq!(sum_memory([0.0].into_iter()), Some(0));
        assert_eq!(sum_memory(std::iter::empty()), None);
        assert_eq!(sum_memory([f64::NAN].into_iter()), None);
    }

    #[test]
    fn gpu_load_uses_the_busiest_engine_and_preserves_missing_data() {
        assert_eq!(busiest_engine([60.0, 70.0, 20.0].into_iter()), Some(70.0));
        assert_eq!(busiest_engine([f64::NAN, -1.0].into_iter()), None);
        assert_eq!(busiest_engine([0.0].into_iter()), Some(0.0));
        assert_eq!(busiest_engine(std::iter::empty()), None);
    }
}
