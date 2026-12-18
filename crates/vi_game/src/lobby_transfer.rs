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
    fn chat_frame_is_session_bound_single_line_and_bounded_utf8() {
        let packet = encode_chat(7, "  Привет, Луна!  ").unwrap();
        assert_eq!(decode_chat(7, &packet), Some("Привет, Луна!"));
        assert!(decode_chat(8, &packet).is_none());
        assert!(decode_chat(7, &packet[..CHAT_HEADER]).is_none());
        assert!(encode_chat(7, "").is_none());
        assert!(encode_chat(7, "a\nb").is_none());
        assert!(encode_chat(7, "a\u{202e}b").is_none());
        assert!(encode_chat(7, &"🚀".repeat(MAX_CHAT_CHARS + 1)).is_none());
        let maximal = encode_chat(7, &"🚀".repeat(MAX_CHAT_CHARS)).unwrap();
        assert!(maximal.len() <= MAX_PACKET);
        let mut malformed = CHAT_PREFIX.to_vec();
        malformed.extend_from_slice(&7u64.to_le_bytes());
        malformed.push(0xff);
        assert!(decode_chat(7, &malformed).is_none());
    }

    #[test]
    fn chat_uses_eos_sender_identity_and_has_its_own_queue() {
        let manifest = Manifest::from_bytes(7, b"world", [0; 32]).unwrap();
        let snapshot = crate::eos::LobbySnapshot {
            local_id: "a".into(), owner_id: "a".into(), members: vec!["a".into(), "b".into()],
            member_names: vec!["Local".into(), "Remote\nPlayer".into()], member_shaders: [2; 4],
            save_name: None, save_revision: None, ready_ids: Vec::new(),
        };
        let (mut session, bridge) = GameSession::new(manifest, &snapshot).unwrap();
        session.send_chat("hello").unwrap();
        let wire = bridge.chat_outgoing.try_recv().unwrap();
        assert_eq!(decode_chat(manifest.id, &wire), Some("hello"));
        assert!(matches!(bridge.outgoing.try_recv(), Err(TryRecvError::Empty)));
        bridge.chat_incoming.try_send(("unknown".into(), encode_chat(7, "ignored").unwrap())).unwrap();
        bridge.chat_incoming.try_send(("b".into(), encode_chat(8, "wrong world").unwrap())).unwrap();
        bridge.chat_incoming.try_send(("b".into(), encode_chat(7, "Local: forged name").unwrap())).unwrap();
        assert_eq!(session.drain_chat(), vec![("Local".into(), "hello".into()),
            ("RemotePlayer".into(), "Local: forged name".into())]);
        assert!(session.drain_chat().is_empty());
        for _ in 0..MAX_CHAT_PENDING {
            bridge.chat_incoming.try_send(("b".into(), encode_chat(7, "spam").unwrap())).unwrap();
        }
        assert!(matches!(bridge.chat_incoming.try_send(("b".into(), encode_chat(7, "spam").unwrap())),
            Err(TrySendError::Full(_))));
        assert!(session.drain_chat().len() <= CHAT_RATE_BURST as usize);
    }

    #[test]
    fn chat_rate_limit_refills_without_affecting_simulation() {
        let now = Instant::now();
        let mut rate = ChatRate::new(now);
        for _ in 0..CHAT_RATE_BURST as usize { assert!(rate.allow(now)); }
        assert!(!rate.allow(now));
        assert!(rate.allow(now + Duration::from_millis(250)));
    }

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
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use anyhow::{anyhow, ensure, Context, Result};
use vi_core::determinism::{TickId, SIMULATION_RULES_VERSION};
use vi_core::lockstep::{Input, Lockstep};
use glam::Vec3;
use crate::sim_worker::{SimWorker, StateHashes, TickRequest};
use crate::peer_pose::{self, PoseTrack, VisualPose};
#[cfg(any(debug_assertions, test))]
use crate::recording::format::TickCommand;
#[cfg(not(any(debug_assertions, test)))]
use crate::network_tick::TickCommand;

const GAME_PREFIX: &[u8; 3] = b"VG2";
// Text is session-scoped, but never part of deterministic simulation input.
const CHAT_PREFIX: &[u8; 3] = b"VC1";
const CHAT_HEADER: usize = 3 + 8;
const MAX_CHAT_CHARS: usize = 256;
const MAX_CHAT_BYTES: usize = 1024;
const MAX_CHAT_PENDING: usize = 64;
const CHAT_RATE_PER_SECOND: f32 = 4.0;
const CHAT_RATE_BURST: f32 = 16.0;

fn chat_character(ch: char) -> bool {
    // No multiline/terminal controls or bidi formatting that can visually
    // impersonate another sender. Natural RTL text itself remains allowed.
    !ch.is_control() && !matches!(ch, '\u{061c}' | '\u{200e}' | '\u{200f}'
        | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{206f}')
}

fn valid_chat_text(text: &str) -> bool {
    !text.is_empty() && text == text.trim() && text.len() <= MAX_CHAT_BYTES
        && text.chars().count() <= MAX_CHAT_CHARS && text.chars().all(chat_character)
}

fn encode_chat(manifest_id: u64, text: &str) -> Option<Vec<u8>> {
    let text = text.trim();
    if !valid_chat_text(text) { return None; }
    let mut packet = CHAT_PREFIX.to_vec();
    packet.extend_from_slice(&manifest_id.to_le_bytes());
    packet.extend_from_slice(text.as_bytes());
    Some(packet)
}

fn decode_chat(manifest_id: u64, packet: &[u8]) -> Option<&str> {
    if !packet.starts_with(CHAT_PREFIX) || packet.len() <= CHAT_HEADER
        || packet.len() > CHAT_HEADER + MAX_CHAT_BYTES { return None; }
    if u64::from_le_bytes(packet[3..CHAT_HEADER].try_into().ok()?) != manifest_id { return None; }
    let text = std::str::from_utf8(&packet[CHAT_HEADER..]).ok()?;
    valid_chat_text(text).then_some(text)
}

fn chat_nickname(name: &str, index: usize) -> String {
    let cleaned: String = name.chars().filter(|ch| chat_character(*ch)).take(64).collect();
    let cleaned = cleaned.trim();
    if cleaned.is_empty() { format!("Игрок {}", index + 1) } else { cleaned.to_owned() }
}

struct ChatRate {
    tokens: f32,
    updated: Instant,
}
impl ChatRate {
    fn new(now: Instant) -> Self { Self { tokens: CHAT_RATE_BURST, updated: now } }
    fn allow(&mut self, now: Instant) -> bool {
        self.tokens = (self.tokens + now.saturating_duration_since(self.updated).as_secs_f32()
            * CHAT_RATE_PER_SECOND).min(CHAT_RATE_BURST);
        self.updated = now;
        if self.tokens < 1.0 { return false; }
        self.tokens -= 1.0;
        true
    }
}

const GAME_WIRE_VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "+wire2");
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

// Latest-only, bounded cosmetic mailboxes. The game packet channel stays independent.
type PoseOutbox = Arc<Mutex<Option<Vec<u8>>>>;
type PoseInbox = Arc<Mutex<BTreeMap<String, (u64, VisualPose)>>>;

pub(crate) struct SessionBridge {
    pub roster: Vec<String>,
    local_id: String,
    outgoing: Receiver<Vec<u8>>,
    incoming: Sender<(String, Vec<u8>)>,
    chat_outgoing: Receiver<Vec<u8>>,
    chat_incoming: SyncSender<(String, Vec<u8>)>,
    pose_outgoing: PoseOutbox,
    pose_incoming: PoseInbox,
    pose_manifest: u64,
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
        // Give gameplay packets priority. Text has its own bounded queue and
        // does not block the simulation transport when the UI is slow.
        for _ in 0..8 {
            match self.chat_outgoing.try_recv() {
                Ok(packet) => {
                    for peer in self.roster.iter().filter(|id| *id != &self.local_id) {
                        if let Err(error) = client.send(peer, &packet) {
                            log::warn!("Could not send game chat: {error:#}");
                        }
                    }
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
        // Send at most the latest cosmetic snapshot after authoritative packets.
        let visual = self.pose_outgoing.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(packet) = visual {
            for peer in self.roster.iter().filter(|id| *id != &self.local_id) {
                if let Err(error) = client.send_visual(peer, &packet) { log::debug!("Visual pose send failed: {error:#}"); }
            }
        }
        for _ in 0..96 {
            let Some((sender, packet)) = client.receive()? else { break };
            if !self.roster.contains(&sender) || sender == self.local_id { continue; }
            if packet.starts_with(GAME_PREFIX) {
                self.incoming.send((sender, packet)).context("Game session ended")?;
            } else if packet.starts_with(CHAT_PREFIX) && packet.len() <= CHAT_HEADER + MAX_CHAT_BYTES {
                // A flooded or departed chat receiver must not block gameplay.
                let _ = self.chat_incoming.try_send((sender, packet));
            }
        }
        // Drain the separate unreliable visual channel only after reliable packets.
        for _ in 0..16 {
            let (sender,packet) = match client.receive_visual() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                Err(error) => { log::debug!("Visual pose receive failed: {error:#}"); break; }
            };
            if sender == self.local_id || !self.roster.contains(&sender) { continue; }
            let Some((sequence,pose)) = peer_pose::decode(self.pose_manifest,&packet) else { continue };
            let mut inbox = self.pose_incoming.lock().unwrap_or_else(|e| e.into_inner());
            if inbox.get(&sender).is_none_or(|(old,_)| sequence > *old) {
                inbox.insert(sender,(sequence,pose));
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
    visual_poses: BTreeMap<u32, PoseTrack>,
    pose_outgoing: PoseOutbox,
    pose_incoming: PoseInbox,
    pose_sequence: u64,
    next_pose_at: Instant,
    #[cfg(any(debug_assertions, test))]
    puppet: Option<peer_pose::DebugPuppet>,
    roster: Vec<String>,
    manifest_id: u64,
    barrier: Lockstep<Vec<u8>>,
    outgoing: Sender<Vec<u8>>,
    incoming: Receiver<(String, Vec<u8>)>,
    chat_outgoing: SyncSender<Vec<u8>>,
    chat_incoming: Receiver<(String, Vec<u8>)>,
    chat_rates: BTreeMap<u32, ChatRate>,
    local_chat: VecDeque<(String, String)>,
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
        let (chat_outgoing, chat_bridge_rx) = mpsc::sync_channel(MAX_CHAT_PENDING);
        let (chat_bridge_tx, chat_incoming) = mpsc::sync_channel(MAX_CHAT_PENDING);
        let pose_outgoing = PoseOutbox::default();
        let pose_incoming = PoseInbox::default();
        let bridge = SessionBridge {
            roster: roster.clone(), local_id: snapshot.local_id.clone(), outgoing: bridge_rx, incoming: bridge_tx,
            chat_outgoing: chat_bridge_rx, chat_incoming: chat_bridge_tx,
            pose_outgoing: pose_outgoing.clone(), pose_incoming: pose_incoming.clone(), pose_manifest: manifest.id,
        };
        let names = roster.iter().enumerate().map(|(index, id)| {
            let name = snapshot.members.iter().position(|member| member == id)
                .and_then(|i| snapshot.member_names.get(i)).map(String::as_str).unwrap_or_default();
            chat_nickname(name, index)
        }).collect();
        let session = Self {
            local_actor, poses: BTreeMap::new(), names, roster, manifest_id: manifest.id, barrier,
            visual_poses: BTreeMap::new(), pose_outgoing, pose_incoming, pose_sequence: 0, next_pose_at: Instant::now(),
            #[cfg(any(debug_assertions, test))]
            puppet: None,
            outgoing, incoming, chat_outgoing, chat_incoming, chat_rates: BTreeMap::new(), local_chat: VecDeque::new(),
            partial: BTreeMap::new(), queue: VecDeque::new(),
            hash_reply: None, hash: None, sent: false, round_done: false, wait_since: Instant::now(),
        };
        Ok((session, bridge))
    }
    pub fn player_count(&self) -> usize { self.roster.len() }

    pub fn send_chat(&mut self, text: &str) -> Result<()> {
        let packet = encode_chat(self.manifest_id, text)
            .context("Сообщение должно содержать 1–256 символов без управляющих символов")?;
        let now = Instant::now();
        ensure!(self.chat_rates.entry(self.local_actor).or_insert_with(|| ChatRate::new(now)).allow(now),
            "Слишком много сообщений; попробуйте чуть позже");
        match self.chat_outgoing.try_send(packet) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => return Err(anyhow!("Очередь сообщений заполнена; попробуйте чуть позже")),
            Err(TrySendError::Disconnected(_)) => return Err(anyhow!("Сетевая сессия завершена")),
        }
        let name = self.names[self.local_actor as usize].clone();
        if self.local_chat.len() == MAX_CHAT_PENDING { self.local_chat.pop_front(); }
        self.local_chat.push_back((name, text.trim().to_owned()));
        Ok(())
    }

    /// The peer identity supplied by EOS, never a field from the packet, selects
    /// the nickname. Invalid chat packets are ignored rather than ending a match.
    pub fn drain_chat(&mut self) -> Vec<(String, String)> {
        let mut lines: Vec<_> = self.local_chat.drain(..).collect();
        for _ in 0..MAX_CHAT_PENDING {
            let Ok((peer, packet)) = self.chat_incoming.try_recv() else { break };
            let Some(actor) = self.roster.iter().position(|id| id == &peer).map(|i| i as u32) else { continue };
            if actor == self.local_actor { continue; }
            let Some(text) = decode_chat(self.manifest_id, &packet) else { continue };
            let now = Instant::now();
            if !self.chat_rates.entry(actor).or_insert_with(|| ChatRate::new(now)).allow(now) { continue; }
            lines.push((self.names[actor as usize].clone(), text.to_owned()));
        }
        lines
    }

    /// The frame loop publishes at 20 Hz even while a deterministic round is blocked.
    /// A stalled bridge retains only the newest cosmetic snapshot instead of a backlog.
    pub fn publish_visual(&mut self, pose: VisualPose, now: Instant) {
        if now < self.next_pose_at { return; }
        self.next_pose_at = now + peer_pose::POSE_INTERVAL;
        let sequence = self.pose_sequence;
        self.pose_sequence = self.pose_sequence.saturating_add(1);
        let Some(packet) = peer_pose::encode(self.manifest_id, sequence, pose) else { return };
        #[cfg(any(debug_assertions, test))]
        if let Some(puppet) = &mut self.puppet { puppet.enqueue(now, packet.clone()); }
        if self.roster.len() > 1 {
            *self.pose_outgoing.lock().unwrap_or_else(|e| e.into_inner()) = Some(packet);
        }
    }

    pub fn poll_visual(&mut self, now: Instant) {
        let packets = std::mem::take(&mut *self.pose_incoming.lock().unwrap_or_else(|e| e.into_inner()));
        for (sender, (sequence,pose)) in packets {
            let Some(actor) = self.roster.iter().position(|id| id == &sender).map(|i| i as u32) else { continue };
            if actor == self.local_actor { continue; }
            self.visual_poses.entry(actor).or_default().push(sequence,pose,now);
        }
        #[cfg(any(debug_assertions, test))]
        if let Some(puppet) = &mut self.puppet { puppet.pump(now,self.manifest_id); }
    }

    /// The same smoothed visual snapshots drive world models and HUD names.
    pub fn render_peers(&self, now: Instant) -> Vec<(String, VisualPose)> {
        let mut peers = Vec::new();
        for (index,name) in self.names.iter().enumerate() {
            let actor = index as u32;
            if actor == self.local_actor { continue; }
            if let Some(state) = self.visual_poses.get(&actor).and_then(|track| track.sample(now)) {
                peers.push((name.clone(),state.pose));
            } else if let Some(state) = self.poses.get(&actor) {
                // Initial pose until the independent visual stream first arrives.
                peers.push((name.clone(),VisualPose {
                    feet: state.feet, heading: state.heading, velocity: Vec3::ZERO,
                    pitch: state.pitch, grounded: state.grounded, body_up: None, body: None, held: None,
                }));
            }
        }
        #[cfg(any(debug_assertions, test))]
        if let Some(sample) = self.puppet.as_ref().and_then(|p| p.sample(now)) {
            peers.push((format!("Манекен · RTT 90 мс · прогноз {} мс",sample.predicted_ms),sample.pose));
        }
        peers
    }

    #[cfg(any(debug_assertions, test))]
    pub fn toggle_puppet(&mut self, offset: Vec3) -> bool {
        if self.puppet.take().is_some() { return false; }
        self.puppet = Some(peer_pose::DebugPuppet::new(offset));
        self.next_pose_at = Instant::now();
        true
    }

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
                    ensure!(input.version == GAME_WIRE_VERSION, "Different game protocol versions (+wire2 required)");
                    ensure!(input.pose.valid(), "Invalid player pose");
                    let mut request = input.command.to_request();
                    ensure!(request.eye.is_finite() && request.focus.is_finite() && request.look.is_finite(), "Invalid player input");
                    request.paused = false;
                    request.budget = Some(vi_sim::SimBudget::default());
                    request.day_night_cycle = true;
                    request.ship_fraction = None;
                    request.send_rocket = false;
                    request.grant_progression = false;
                    // Debug world commands are local test aids, not multiplayer input.
                    #[cfg(any(debug_assertions, test))]
                    ensure!(!request.inventory_actions.iter().any(|action| matches!(action, crate::tools::InventoryAction::Debug(_))),
                        "Debug command is not valid multiplayer input");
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
        let bytes = serde_json::to_vec(&GameInput { version: GAME_WIRE_VERSION.into(), command: TickCommand::from_request(request), pose })?;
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
