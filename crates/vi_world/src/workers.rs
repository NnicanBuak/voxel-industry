//! Fire-and-forget streaming jobs (region generation, cave silhouettes, LOD pyramids) run on
//! their own rayon pool below normal priority. Per-frame parallel work of the render thread
//! (`par_iter` inside a sync) stays on the global pool: when both shared one pool, a frame's
//! short parallel loop queued behind dozens of millisecond-long jobs and stalled for 10-20 ms.

use std::sync::OnceLock;

/// Threads of the streaming pool: all cores but one, so the render thread keeps a core.
fn pool_threads() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(1).max(1))
}

fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(pool_threads())
            .thread_name(|i| format!("vi-stream-{i}"))
            .start_handler(|_| lower_current_thread_priority())
            .build()
            .expect("streaming thread pool")
    })
}

/// Queues `job` on the streaming pool and returns at once; parallel iterators inside the job
/// stay on that pool. Results must travel back through a channel.
pub fn spawn_streaming(job: impl FnOnce() + Send + 'static) {
    pool().spawn(job);
}

/// Puts the calling thread slightly below normal priority, so frame-critical threads keep their
/// time slices while long jobs occupy every other core.
#[cfg(windows)]
pub fn lower_current_thread_priority() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> *mut core::ffi::c_void;
        fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
    }
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    // SAFETY: GetCurrentThread returns a pseudo handle valid for the calling thread only, which
    // is the only place it is used.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

/// Puts the calling thread slightly below normal priority (no-op on this platform).
#[cfg(not(windows))]
pub fn lower_current_thread_priority() {}
