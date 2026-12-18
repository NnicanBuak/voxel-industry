//! Bounded transfer of one save image over an ordered lobby connection.
use sha2::{Digest, Sha256};

const PREFIX: &[u8; 3] = b"VS1";
const HEADER: usize = 4;
const MAX_PACKET: usize = 1170;
const CHUNK_BYTES: usize = MAX_PACKET - HEADER - 12;
pub(crate) const MAX_SAVE: usize = 64 * 1024 * 1024;
type Hash = [u8; 32];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Manifest {
    pub id: u64,
    pub size: usize,
    pub hash: Hash,
    pub context: Hash,
}

pub(crate) enum Frame<'a> {
    Begin(Manifest),
    Start(Manifest),
    Chunk { id: u64, offset: usize, data: &'a [u8] },
    Ack { id: u64, hash: Hash },
}

impl Manifest {
    pub fn from_bytes(id: u64, data: &[u8], context: Hash) -> Option<Self> {
        (1..=MAX_SAVE).contains(&data.len()).then(|| Self {
            id,
            size: data.len(),
            hash: Sha256::digest(data).into(),
            context,
        })
    }

    pub fn begin(self) -> Vec<u8> {
        let mut packet = packet(1, self.id);
        packet.extend_from_slice(&(self.size as u32).to_le_bytes());
        packet.extend_from_slice(&self.hash);
        packet.extend_from_slice(&self.context);
        packet
    }

    pub fn start(self) -> Vec<u8> {
        let mut bytes = self.begin(); bytes[3] = 4; bytes
    }

    pub fn chunk(self, data: &[u8], offset: usize) -> Option<(Vec<u8>, usize)> {
        if offset >= self.size || data.len() != self.size {
            return None;
        }
        let end = (offset + CHUNK_BYTES).min(self.size);
        let mut packet = packet(2, self.id);
        packet.extend_from_slice(&(offset as u32).to_le_bytes());
        packet.extend_from_slice(&data[offset..end]);
        Some((packet, end))
    }

    pub fn ack(self) -> Vec<u8> {
        let mut packet = packet(3, self.id);
        packet.extend_from_slice(&self.hash);
        packet
    }
}

fn packet(kind: u8, id: u64) -> Vec<u8> {
    let mut packet = PREFIX.to_vec();
    packet.push(kind);
    packet.extend_from_slice(&id.to_le_bytes());
    packet
}

pub(crate) fn decode(packet: &[u8]) -> Option<Frame<'_>> {
    if !packet.starts_with(PREFIX) || packet.len() > MAX_PACKET {
        return None;
    }
    let id = u64::from_le_bytes(packet.get(4..12)?.try_into().ok()?);
    match (packet[3], packet.len()) {
        (1 | 4, 80) => {
            let size = u32::from_le_bytes(packet[12..16].try_into().ok()?) as usize;
            (1..=MAX_SAVE).contains(&size).then(|| {
                let manifest = Manifest { id, size, hash: packet[16..48].try_into().unwrap(), context: packet[48..80].try_into().unwrap() };
                if packet[3] == 4 { Frame::Start(manifest) } else { Frame::Begin(manifest) }
            })
        }
        (2, 17..) => Some(Frame::Chunk {
            id,
            offset: u32::from_le_bytes(packet[12..16].try_into().ok()?) as usize,
            data: &packet[16..],
        }),
        (3, 44) => Some(Frame::Ack { id, hash: packet[12..44].try_into().ok()? }),
        _ => None,
    }
}

pub(crate) struct Incoming {
    pub manifest: Manifest,
    bytes: Vec<u8>,
}

impl Incoming {
    pub fn new(manifest: Manifest) -> Self {
        Self { manifest, bytes: Vec::new() }
    }

    /// Ordered packets must complete a contiguous image with the announced hash.
    pub fn append(&mut self, offset: usize, data: &[u8]) -> Result<bool, &'static str> {
        if offset != self.bytes.len() || data.len() > self.manifest.size - offset {
            return Err("Invalid save image offset or size");
        }
        self.bytes.extend_from_slice(data);
        if self.bytes.len() < self.manifest.size {
            return Ok(false);
        }
        let actual: Hash = Sha256::digest(&self.bytes).into();
        if actual != self.manifest.hash {
            return Err("Invalid save image checksum");
        }
        Ok(true)
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_frame_identifies_the_exact_prepared_world() {
        let manifest = Manifest::from_bytes(33, b"world", [5;32]).unwrap();
        assert!(matches!(decode(&manifest.start()), Some(Frame::Start(value)) if value == manifest));
        assert!(matches!(decode(&manifest.begin()), Some(Frame::Begin(value)) if value == manifest));
        assert!(decode(&manifest.start()[..79]).is_none());
    }

    #[test]
    fn save_image_round_trip_requires_order_and_matching_hash() {
        let bytes = vec![47; CHUNK_BYTES * 2 + 19];
        let manifest = Manifest::from_bytes(1, &bytes, [3; 32]).unwrap();
        let Frame::Begin(header) = decode(&manifest.begin()).unwrap() else { panic!("missing header") };
        let mut incoming = Incoming::new(header);
        assert_eq!(header.context, manifest.context);
        assert!(incoming.append(1, &[47]).is_err());
        let mut offset = 0;
        while let Some((packet, end)) = manifest.chunk(&bytes, offset) {
            let Frame::Chunk { id, offset: packet_offset, data } = decode(&packet).unwrap() else { panic!("missing chunk") };
            assert_eq!(id, 1);
            assert_eq!(incoming.append(packet_offset, data), Ok(end == bytes.len()));
            offset = end;
        }
        let Frame::Ack { id, hash } = decode(&incoming.manifest.ack()).unwrap() else { panic!("missing acknowledgement") };
        assert_eq!(id, manifest.id);
        assert_eq!(hash, manifest.hash);
        let mut corrupt = Incoming::new(manifest);
        assert!(corrupt.append(0, &vec![0; bytes.len()]).is_err());
    }
}


// Game transport uses the same authenticated EOS socket, but a separate bounded frame format.
// The lobby worker owns EOS; the game owns deterministic input collection and simulation.
use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};
use anyhow::{anyhow, ensure, Context, Result};
use vi_core::determinism::{TickId, SIMULATION_RULES_VERSION};
use vi_core::lockstep::{Input, Lockstep};
use glam::Vec3;
use crate::sim_worker::{SimWorker, StateHashes, TickRequest};
#[cfg(any(debug_assertions, test))]
use crate::recording::format::TickCommand;
#[cfg(not(any(debug_assertions, test)))]
use crate::network_tick::TickCommand;

const GAME_PREFIX: &[u8; 3] = b"VG2";
const INPUT_HEADER: usize = 3 + 8 + 4 + 8 + 8 + 4 + 4;
const MAX_INPUT: usize = 64 * 1024;
const GAME_CHUNK: usize = MAX_PACKET - INPUT_HEADER;
const SESSION_TIMEOUT: Duration = Duration::from_secs(180);
const ROUND_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct PeerPose {
    pub feet: Vec3,
    pub heading: Vec3,
    pub pitch: f32,
    pub grounded: bool,
}
impl PeerPose {
    pub fn from_player(p: &vi_physics::Player) -> Self {
        Self { feet: p.feet, heading: p.heading, pitch: p.pitch, grounded: p.grounded }
    }
    fn valid(&self) -> bool {
        self.feet.is_finite() && self.heading.is_finite() && self.heading.length_squared() > 0.01
            && self.pitch.is_finite()
    }
}
#[derive(serde::Serialize, serde::Deserialize)]
struct GameInput {
    version: String,
    command: TickCommand,
    pose: PeerPose,
}

pub(crate) struct SessionBridge {
    pub roster: Vec<String>,
    local_id: String,
    outgoing: Receiver<Vec<u8>>,
    incoming: Sender<(String, Vec<u8>)>,
}
impl SessionBridge {
    pub fn pump(&self, client: &mut crate::eos::LobbyClient) -> Result<()> {
        for _ in 0..96 {
            match self.outgoing.try_recv() {
                Ok(packet) => {
                    for peer in self.roster.iter().filter(|id| *id != &self.local_id) {
                        client.send(peer, &packet)?;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(anyhow!("Game session ended")),
            }
        }
        for _ in 0..96 {
            let Some((sender, packet)) = client.receive()? else { break };
            if packet.starts_with(GAME_PREFIX) && self.roster.contains(&sender) && sender != self.local_id {
                self.incoming.send((sender, packet)).context("Game session ended")?;
            }
        }
        Ok(())
    }
}

struct PendingPacket { hash: u64, size: usize, bytes: Vec<u8> }
pub(crate) struct GameSession {
    pub local_actor: u32,
    pub poses: BTreeMap<u32, PeerPose>,
    pub names: Vec<String>,
    roster: Vec<String>,
    manifest_id: u64,
    barrier: Lockstep<Vec<u8>>,
    outgoing: Sender<Vec<u8>>,
    incoming: Receiver<(String, Vec<u8>)>,
    partial: BTreeMap<(u64, u32), PendingPacket>,
    queue: VecDeque<(u32, TickRequest)>,
    hash_reply: Option<Receiver<StateHashes>>,
    hash: Option<u64>,
    sent: bool,
    round_done: bool,
    wait_since: Instant,
}
impl GameSession {
    pub fn new(manifest: Manifest, snapshot: &crate::eos::LobbySnapshot) -> Result<(Self, SessionBridge)> {
        let mut roster = snapshot.members.clone();
        roster.sort_unstable();
        let owner = roster.iter().position(|id| id == &snapshot.owner_id).context("Lobby owner missing")?;
        roster.remove(owner);
        roster.insert(0, snapshot.owner_id.clone());
        let local_actor = roster.iter().position(|id| id == &snapshot.local_id).context("Local player missing")? as u32;
        let barrier = Lockstep::new(0..roster.len() as u32, TickId::ZERO).context("A game requires one to four players")?;
        let (outgoing, bridge_rx) = mpsc::channel();
        let (bridge_tx, incoming) = mpsc::channel();
        let bridge = SessionBridge { roster: roster.clone(), local_id: snapshot.local_id.clone(), outgoing: bridge_rx, incoming: bridge_tx };
        let names = roster.iter().enumerate().map(|(index, id)| {
            snapshot.members.iter().position(|member| member == id)
                .and_then(|i| snapshot.member_names.get(i)).filter(|name| !name.is_empty()).cloned()
                .unwrap_or_else(|| format!("Игрок {}", index + 1))
        }).collect();
        let session = Self {
            local_actor, poses: BTreeMap::new(), names, roster, manifest_id: manifest.id, barrier,
            outgoing, incoming, partial: BTreeMap::new(), queue: VecDeque::new(),
            hash_reply: None, hash: None, sent: false, round_done: false, wait_since: Instant::now(),
        };
        Ok((session, bridge))
    }
    pub fn player_count(&self) -> usize { self.roster.len() }

    fn receive(&mut self, peer: String, data: Vec<u8>) -> Result<()> {
        if data.len() < INPUT_HEADER || !data.starts_with(GAME_PREFIX) { return Ok(()); }
        let number = |a: usize| u64::from_le_bytes(data[a..a+8].try_into().unwrap());
        let short = |a: usize| u32::from_le_bytes(data[a..a+4].try_into().unwrap());
        if number(3) != self.manifest_id { return Ok(()); }
        ensure!(short(11) == SIMULATION_RULES_VERSION, "Incompatible simulation rules");
        let round = number(15);
        let hash = number(23);
        let size = short(31) as usize;
        let offset = short(35) as usize;
        let actor = self.roster.iter().position(|id| id == &peer).context("Unknown player")? as u32;
        let next = self.barrier.next_tick().0;
        if round < next { return Ok(()); }
        ensure!(round <= next.saturating_add(1), "Peer advanced beyond the input window");
        ensure!((1..=MAX_INPUT).contains(&size) && offset < size && data.len() > INPUT_HEADER
            && data.len() - INPUT_HEADER <= size - offset, "Invalid game input size");
        let entry = self.partial.entry((round, actor)).or_insert_with(|| PendingPacket { hash, size, bytes: Vec::new() });
        ensure!(entry.hash == hash && entry.size == size && entry.bytes.len() == offset, "Invalid ordered game input");
        entry.bytes.extend_from_slice(&data[INPUT_HEADER..]);
        if entry.bytes.len() == size {
            let entry = self.partial.remove(&(round, actor)).unwrap();
            self.barrier.submit(TickId(round), actor, Input { previous_hash: hash, commands: vec![entry.bytes] })
                .map_err(|error| anyhow!("Network input rejected: {error:?}"))?;
        }
        Ok(())
    }
    /// Receive authenticated batches, then submit exactly one canonical actor step at a time.
    /// No local simulation can overtake a missing participant input.
    pub fn service(&mut self, worker: &mut SimWorker) -> Result<()> {
        for _ in 0..256 {
            match self.incoming.try_recv() {
                Ok((peer, bytes)) => self.receive(peer, bytes)?,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(anyhow!("Сетевая сессия завершена")),
            }
        }
        if worker.busy() { return Ok(()); }
        if let Some((actor, request)) = self.queue.pop_front() {
            worker.submit_network(actor, request)?;
            return Ok(());
        }
        if self.round_done {
            self.round_done = false;
            self.sent = false;
            self.hash = None;
            self.wait_since = Instant::now();
        }
        if self.hash.is_none() {
            if self.hash_reply.is_none() { self.hash_reply = Some(worker.request_state_hashes()?); }
            match self.hash_reply.as_ref().unwrap().try_recv() {
                Ok(hashes) => { self.hash = Some(hashes.total); self.hash_reply = None; }
                Err(TryRecvError::Empty) => return Ok(()),
                Err(TryRecvError::Disconnected) => return Err(anyhow!("Simulation hash worker stopped")),
            }
        }
        if self.sent {
            if let Some(batch) = self.barrier.take_ready(self.hash.unwrap())
                .map_err(|error| anyhow!("Рассинхронизация: {error:?}"))? {
                for (actor, input) in batch {
                    ensure!(input.commands.len() == 1, "Invalid network command batch");
                    let input: GameInput = serde_json::from_slice(&input.commands[0]).context("Invalid network command")?;
                    ensure!(input.version == env!("CARGO_PKG_VERSION"), "Different game versions");
                    ensure!(input.pose.valid(), "Invalid player pose");
                    let mut request = input.command.to_request();
                    ensure!(request.eye.is_finite() && request.focus.is_finite() && request.look.is_finite(), "Invalid player input");
                    request.paused = false;
                    request.budget = Some(vi_sim::SimBudget::default());
                    request.day_night_cycle = true;
                    request.ship_fraction = None;
                    request.send_rocket = false;
                    request.grant_progression = false;
                    self.poses.insert(actor, input.pose);
                    self.queue.push_back((actor, request));
                }
                self.round_done = true;
                if let Some((actor, request)) = self.queue.pop_front() { worker.submit_network(actor, request)?; }
            } else {
                let timeout = if self.barrier.next_tick() == TickId(1) { SESSION_TIMEOUT } else { ROUND_TIMEOUT };
                ensure!(self.wait_since.elapsed() < timeout, "Игрок не ответил: сетевая сессия остановлена");
            }
        }
        Ok(())
    }
    pub fn can_submit(&self) -> bool {
        !self.sent && !self.round_done && self.queue.is_empty() && self.hash.is_some()
    }
    pub fn submit(&mut self, request: &TickRequest, pose: PeerPose) -> Result<()> {
        ensure!(self.can_submit(), "A network round is already pending");
        let round = self.barrier.next_tick();
        let hash = self.hash.unwrap();
        let bytes = serde_json::to_vec(&GameInput { version: env!("CARGO_PKG_VERSION").into(), command: TickCommand::from_request(request), pose })?;
        ensure!((1..=MAX_INPUT).contains(&bytes.len()), "Game input exceeds the protocol limit");
        for (index, chunk) in bytes.chunks(GAME_CHUNK).enumerate() {
            let mut packet = GAME_PREFIX.to_vec();
            packet.extend_from_slice(&self.manifest_id.to_le_bytes());
            packet.extend_from_slice(&SIMULATION_RULES_VERSION.to_le_bytes());
            packet.extend_from_slice(&round.0.to_le_bytes());
            packet.extend_from_slice(&hash.to_le_bytes());
            packet.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            packet.extend_from_slice(&((index * GAME_CHUNK) as u32).to_le_bytes());
            packet.extend_from_slice(chunk);
            self.outgoing.send(packet).context("EOS transport stopped")?;
        }
        self.barrier.submit(round, self.local_actor, Input { previous_hash: hash, commands: vec![bytes] })
            .map_err(|error| anyhow!("Local input rejected: {error:?}"))?;
        self.sent = true;
        self.wait_since = Instant::now();
        Ok(())
    }
}
