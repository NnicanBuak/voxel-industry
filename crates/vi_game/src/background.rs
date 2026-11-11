//! Keeps heavy start-up work (moon generation, first mesh, GPU upload) from starving the window
//! thread and the desktop: it runs on its own rayon pool below normal priority with one core
//! left free. The global pool stays untouched for per-frame work such as streaming and meshing,
//! so a frame never queues behind a multi-second job.

use std::sync::OnceLock;

/// Threads of the background pool: all cores but one.
fn pool_threads() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(1).max(1))
}

fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(pool_threads())
            .thread_name(|i| format!("vi-background-{i}"))
            .start_handler(|_| vi_world::workers::lower_current_thread_priority())
            .build()
            .expect("background thread pool")
    })
}

/// Runs `job` on the background pool; parallel iterators inside it stay on that pool.
/// Blocks the calling thread, so call it from a worker thread, never from the window thread.
pub fn run<T: Send>(job: impl FnOnce() -> T + Send) -> T {
    pool().install(job)
}
