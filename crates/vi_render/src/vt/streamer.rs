//! Background page loading: worker threads read single page records from the pack, decompress
//! them and build the atlas mips; the render thread only receives finished pages.
use super::asset::{read_record, PackFile, PageRecord};
use super::baker::{page_mips, LAYER_KINDS};
use super::{compression, LAYERS};
use anyhow::Result;
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    path::PathBuf,
    sync::{
        mpsc::{channel, Receiver, Sender},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

/// Registration id and absolute page table entry.
pub(crate) type PageKey = (u64, u32);

pub(crate) struct Job {
    pub key: PageKey,
    pub pack: Arc<PackFile>,
    pub records: [PageRecord; LAYERS],
    /// Encode the mips as BC7 instead of keeping RGBA8.
    pub compressed: bool,
}

/// Hardware mips of each layer, in the atlas format.
pub(crate) type PageLayers = [Option<Vec<Vec<u8>>>; LAYERS];

pub(crate) struct Loaded {
    pub key: PageKey,
    pub layers: Result<PageLayers>,
    /// Worker time spent reading and decoding.
    pub cpu: Duration,
}

pub(crate) struct Streamer {
    jobs: Option<Sender<Job>>,
    results: Receiver<Loaded>,
    workers: Vec<std::thread::JoinHandle<()>>,
    in_flight: HashSet<PageKey>,
}

impl Streamer {
    pub fn new(threads: usize) -> Self {
        let (jobs, job_rx) = channel::<Job>();
        let (result_tx, results) = channel();
        let job_rx = Arc::new(Mutex::new(job_rx));
        let workers = (0..threads.max(1))
            .filter_map(|i| {
                let (rx, tx) = (job_rx.clone(), result_tx.clone());
                std::thread::Builder::new().name(format!("vt-stream-{i}")).spawn(move || worker(rx, tx)).ok()
            })
            .collect();
        Self { jobs: Some(jobs), results, workers, in_flight: HashSet::new() }
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    pub fn is_loading(&self, key: PageKey) -> bool {
        self.in_flight.contains(&key)
    }

    pub fn submit(&mut self, job: Job) {
        if self.in_flight.insert(job.key) {
            if let Some(jobs) = &self.jobs {
                let key = job.key;
                if jobs.send(job).is_err() {
                    self.in_flight.remove(&key);
                }
            }
        }
    }

    /// A finished page, if any; never blocks.
    pub fn try_recv(&mut self) -> Option<Loaded> {
        let loaded = self.results.try_recv().ok()?;
        self.in_flight.remove(&loaded.key);
        Some(loaded)
    }
}

impl Drop for Streamer {
    fn drop(&mut self) {
        self.jobs = None;
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

fn worker(jobs: Arc<Mutex<Receiver<Job>>>, results: Sender<Loaded>) {
    let mut files: HashMap<PathBuf, File> = HashMap::new();
    loop {
        let job = match jobs.lock() {
            Ok(rx) => rx.recv(),
            Err(_) => return,
        };
        let Ok(job) = job else { return };
        let start = Instant::now();
        let layers = load(&mut files, &job);
        if results.send(Loaded { key: job.key, layers, cpu: start.elapsed() }).is_err() {
            return;
        }
    }
}

fn load(files: &mut HashMap<PathBuf, File>, job: &Job) -> Result<PageLayers> {
    let file = match files.entry(job.pack.path.clone()) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => e.insert(File::open(&job.pack.path)?),
    };
    let mut layers: PageLayers = Default::default();
    for (layer, record) in job.records.iter().enumerate() {
        if record.len > 0 {
            let mips = page_mips(LAYER_KINDS[layer], read_record(file, *record)?);
            layers[layer] = Some(if job.compressed { compression::compress_mips(&mips) } else { mips.into() });
        }
    }
    Ok(layers)
}
