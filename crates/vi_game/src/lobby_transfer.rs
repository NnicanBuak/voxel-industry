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
    fn debug_control_wire_is_host_only_exact_target_and_finite() {
        let control = PlayerControl::TeleportNear { feet: Vec3::new(10.0, 20.0, 30.0), heading: Vec3::Z };
        let packet = encode_control(71, 2, 5, control).unwrap();
        assert_eq!(decode_control(71, 2, 0, &packet), Some((5, control)));
        assert!(decode_control(71, 2, 1, &packet).is_none());
        assert!(decode_control(71, 1, 0, &packet).is_none());
        assert!(decode_control(72, 2, 0, &packet).is_none());
        assert!(decode_control(71, 0, 0, &packet).is_none());
        assert!(decode_control(71, 2, 0, &packet[..packet.len() - 1]).is_none());
        let mut malformed = packet.clone();
        malformed[23] = 77;
        assert!(decode_control(71, 2, 0, &malformed).is_none());
        malformed = packet.clone();
        malformed[CONTROL_HEADER..CONTROL_HEADER+4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(decode_control(71, 2, 0, &malformed).is_none());
        assert!(encode_control(71, 2, 6, PlayerControl::Teleport(Vec3::splat(f32::INFINITY))).is_none());
        let fly = encode_control(71, 2, 6, PlayerControl::ToggleFly).unwrap();
        assert_eq!(decode_control(71, 2, 0, &fly), Some((6, PlayerControl::ToggleFly)));
    }

    #[test]
    fn player_resolution_is_case_aware_and_duplicate_names_need_roster_number() {
        let names = vec!["Alpha Base".to_owned(), "alpha base".to_owned(), "Боб".to_owned()];
        assert!(resolve_player_index(&names, "ALPHA BASE").is_err());
        assert!(resolve_player_index(&names, "Манекен").is_err());
        assert_eq!(resolve_player_index(&names, "#2"), Ok(1));
        assert_eq!(resolve_player_index(&names, "боб"), Ok(2));
        assert!(resolve_player_index(&names, "#0").is_err());
        assert!(resolve_player_index(&names, "#4").is_err());
    }

    #[test]
    fn debug_controls_target_only_one_peer_and_ignore_forgery_replay() {
        let manifest = Manifest::from_bytes(71, b"world", [0; 32]).unwrap();
        let snapshot = |local: &str| crate::eos::LobbySnapshot {
            running: false,
            local_id: local.into(), owner_id: "host".into(), members: vec!["host".into(), "peer".into(), "other".into()],
            member_names: vec!["Host".into(), "Peer".into(), "Other".into()], member_shaders: [2; 4],
            save_name: None, save_revision: None, ready_ids: Vec::new(),
        };
        let (mut host, host_bridge) = GameSession::new(manifest, &snapshot("host")).unwrap();
        let (mut peer, peer_bridge) = GameSession::new(manifest, &snapshot("peer")).unwrap();
        let actor = host.resolve_debug_player("Peer").unwrap();
        assert_eq!(peer.local_actor, actor);
        assert!(peer.send_player_control(0, PlayerControl::ToggleFly).is_err());
        host.send_player_control(actor, PlayerControl::ToggleFly).unwrap();
        let (destination, packet) = host_bridge.control_outgoing.try_recv().unwrap();
        assert_eq!(destination, "peer");
        peer_bridge.control_incoming.try_send(("other".into(), packet.clone())).unwrap();
        peer_bridge.control_incoming.try_send(("host".into(), packet.clone())).unwrap();
        peer_bridge.control_incoming.try_send(("host".into(), packet)).unwrap();
        assert_eq!(peer.drain_player_controls(), vec![PlayerControl::ToggleFly]);
        assert!(peer.drain_player_controls().is_empty());
        assert!(matches!(host_bridge.outgoing.try_recv(), Err(TryRecvError::Empty)));
    }

    #[test]
    fn host_grant_isolates_desync_and_disconnection_without_restarting_healthy_peers() {
        let manifest = Manifest::from_bytes(88, b"world", [0; 32]).unwrap();
        let snapshot = |local: &str| crate::eos::LobbySnapshot {
            local_id: local.into(), owner_id: "host".into(),
            members: vec!["host".into(), "a".into(), "b".into(), "c".into()],
            member_names: vec!["Host".into(), "A".into(), "B".into(), "C".into()],
            member_shaders: [2; 4], save_name: None, save_revision: None,
            ready_ids: Vec::new(), running: true,
        };
        let (mut host, bridge) = GameSession::new(manifest, &snapshot("host")).unwrap();
        let (mut good, _) = GameSession::new(manifest, &snapshot("a")).unwrap();
        let (mut bad, _) = GameSession::new(manifest, &snapshot("b")).unwrap();
        let input = |hash, byte| Input { previous_hash: hash, commands: vec![vec![byte]] };
        let tick = TickId(1);
        host.confirmed_hashes.insert(TickId::ZERO, 100);
        host.barrier.submit(tick, 0, input(0, 1)).unwrap();
        host.barrier.submit(tick, 1, input(0, 2)).unwrap();
        assert!(host.check_reported_hash(2, tick, TickId::ZERO, 101).is_err());
        host.retire(2);
        bridge.update_presence(&["host".into(), "a".into(), "b".into()]);
        let canonical = host.host_batch(100).unwrap().unwrap();
        assert_eq!(host.active_mask, 0b0011);
        assert!(host.take_roster_changed());
        assert!(!host.take_roster_changed());
        let (peers, grant) = bridge.outgoing.try_recv().unwrap();
        assert_eq!(peers, vec!["a".to_string(), "b".to_string()]);
        // A non-host cannot forge a commitment.
        good.receive("b".into(), grant.clone()).unwrap();
        assert!(good.guest_batch(100).unwrap().is_none());
        good.receive("host".into(), grant.clone()).unwrap();
        assert_eq!(good.guest_batch(100).unwrap(), Some(canonical));
        assert_eq!(good.barrier.next_tick(), TickId(2));
        assert_eq!(good.active_mask, 0b0011);
        assert!(bad.receive("host".into(), grant).is_err());
        // A rejoined transport identity remains retired for this match.
        bridge.update_presence(&snapshot("host").members);
        host.barrier.submit(TickId(2), 0, input(0, 4)).unwrap();
        host.barrier.submit(TickId(2), 1, input(0, 5)).unwrap();
        assert!(host.host_batch(102).unwrap().is_some());
        let (peers, _) = bridge.outgoing.try_recv().unwrap();
        assert_eq!(peers, vec!["a".to_string()]);
        assert_eq!(host.active_mask, 0b0011);
    }

    #[test]
    fn actual_sessions_pipeline_local_actions_and_verified_grants_before_round_trip() {
        use crate::sim_worker::tests::{finish, request};
        use crate::tools::{InventoryAction, Toolbelt};
        use crate::meteors::MeteorSystem;
        use vi_world::test_util::small_world;

        let manifest = Manifest::from_bytes(99, b"world", [0; 32]).unwrap();
        let snapshot = |local: &str| crate::eos::LobbySnapshot {
            local_id: local.into(), owner_id: "host".into(), members: vec!["host".into(), "guest".into()],
            member_names: vec!["Host".into(), "Guest".into()], member_shaders: [2; 4],
            save_name: None, save_revision: None, ready_ids: Vec::new(), running: true,
        };
        let (mut host, host_bridge) = GameSession::new(manifest, &snapshot("host")).unwrap();
        let (mut guest, guest_bridge) = GameSession::new(manifest, &snapshot("guest")).unwrap();
        let world = small_world(96);
        let focus = world.center() + Vec3::Y * (world.radius() + 16.0);
        let a = world.materials().require("regolith").unwrap();
        let b = world.materials().require("anorthosite_sand").unwrap();
        let worker = || {
            let world = world.simulation_snapshot();
            let sim = vi_sim::GranularSim::new(&world);
            let machines = vi_machines::MachineSystem::new(world.materials()).unwrap();
            let mut tools = Toolbelt::new();
            tools.backpack.insert(a, 4);
            tools.backpack.insert(b, 4);
            SimWorker::new(world, sim, machines, tools, MeteorSystem::quiet(), 0).unwrap()
        };
        let (mut hw, mut gw) = (worker(), worker());
        let start = Instant::now();
        while !host.can_submit() || !guest.can_submit() {
            host.service(&mut hw).unwrap(); guest.service(&mut gw).unwrap();
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(1));
        }
        let initial_hash = host.hash.unwrap();
        assert_eq!(guest.hash, host.hash);
        let pose = PeerPose { feet: focus, heading: Vec3::Z, pitch: 0.0, grounded: false };
        let neutral = request(focus, false);
        for material in [a, b] {
            let mut proposal = neutral.clone();
            proposal.inventory_actions.push(InventoryAction::Analyze { material });
            proposal.controls.rail_mode = vi_machines::rail_geometry::RailMode::Corner;
            host.submit(&mut hw, &proposal, pose.clone(), Vec::new()).unwrap();
            let result = finish(&mut hw);
            assert!(!result.confirmed);
            assert_eq!(result.network_actors[0].tools.backpack[&material], 3);
            assert_eq!(result.network_actors[0].tools.rail_mode, vi_machines::rail_geometry::RailMode::Corner);
            guest.submit(&mut gw, &neutral, pose.clone(), Vec::new()).unwrap();
            assert!(!finish(&mut gw).confirmed);
        }
        // Sustain several ticks of transport delay and fill the bounded queue.
        // The two actual actions above were already applied.
        for _ in 2..MAX_PREDICTED_ROUNDS {
            host.submit(&mut hw, &neutral, pose.clone(), Vec::new()).unwrap();
            assert!(!finish(&mut hw).confirmed);
            guest.submit(&mut gw, &neutral, pose.clone(), Vec::new()).unwrap();
            assert!(!finish(&mut gw).confirmed);
        }
        assert_eq!(host.local_pending.len(), MAX_PREDICTED_ROUNDS);
        assert_eq!(guest.local_pending.len(), MAX_PREDICTED_ROUNDS);
        assert!(!host.can_submit() && !guest.can_submit());
        assert_eq!(host.confirmed_tick, TickId::ZERO);
        assert_eq!(hw.request_state_hashes().unwrap().recv().unwrap().total, initial_hash);
        assert_eq!(gw.request_state_hashes().unwrap().recv().unwrap().total, initial_hash);
        // Deliver the ahead-of-time guest proposals together.
        while let Ok((peers, packet)) = guest_bridge.outgoing.try_recv() {
            assert_eq!(peers, vec!["host".to_owned()]);
            host_bridge.incoming.send(("guest".into(), packet)).unwrap();
        }
        // Host can issue the entire window without requiring a new guest
        // proposal or round-trip hash after grant one.
        for round in 1..=MAX_PREDICTED_ROUNDS as u64 {
            let start = Instant::now();
            loop {
                host.service(&mut hw).unwrap();
                if hw.busy() { break; }
                assert!(start.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            let result = finish(&mut hw);
            assert!(result.confirmed);
            assert_eq!(result.tick, TickId(round));
        }
        // Guest receives all grants before applying any, including correct
        // checkpoint and order validation. No duplicate action is applied.
        while let Ok((peers, packet)) = host_bridge.outgoing.try_recv() {
            assert_eq!(peers, vec!["guest".to_owned()]);
            guest_bridge.incoming.send(("host".into(), packet)).unwrap();
        }
        for round in 1..=MAX_PREDICTED_ROUNDS as u64 {
            let start = Instant::now();
            loop {
                guest.service(&mut gw).unwrap();
                if gw.busy() { break; }
                assert!(start.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(1));
            }
            let result = finish(&mut gw);
            assert!(result.confirmed);
            assert_eq!(result.tick, TickId(round));
        }
        assert!(host.local_pending.is_empty() && guest.local_pending.is_empty());
        assert_eq!(hw.request_state_hashes().unwrap().recv().unwrap(),
            gw.request_state_hashes().unwrap().recv().unwrap());
        assert!(host.check_reported_hash(1, TickId(3), TickId::ZERO, initial_hash).is_ok());
        assert!(host.check_reported_hash(1, TickId(3), TickId::ZERO, initial_hash ^ 1).is_err());
    }

    #[test]
    fn canonical_grant_payload_validates_mask_order_and_bounded_size() {
        let batch = BTreeMap::from([
            (0, Input { previous_hash: 9, commands: vec![vec![1, 2]] }),
            (3, Input { previous_hash: 9, commands: vec![vec![3; MAX_INPUT]] }),
        ]);
        let bytes = encode_round(0b1001, &batch).unwrap();
        assert_eq!(decode_round(0b1001, &bytes, 9), Some(batch));
        assert!(decode_round(0b0011, &bytes, 9).is_none());
        assert!(decode_round(0b1000, &bytes, 9).is_none());
        assert!(decode_round(0b1001, &bytes[..bytes.len()-1], 9).is_none());
        let mut extra = bytes;
        extra.push(0);
        assert!(decode_round(0b1001, &extra, 9).is_none());
    }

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
            running: false,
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
use vi_core::determinism::{TickId, NETWORK_SIMULATION_RULES_VERSION};
use vi_core::lockstep::{Input, Lockstep};
use vi_core::prediction::MAX_PREDICTED_ROUNDS;
use glam::Vec3;
use crate::sim_worker::{SimWorker, StateHashes, TickRequest};
use crate::peer_pose::{self, PoseTrack, VisualPose};
use crate::voice::{self, Frame as VoiceFrame};
#[cfg(any(debug_assertions, test))]
use crate::recording::format::TickCommand;
#[cfg(not(any(debug_assertions, test)))]
use crate::network_tick::TickCommand;

const GAME_PREFIX: &[u8; 3] = b"VG3";
const GRANT_PREFIX: &[u8; 3] = b"VR3";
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

// Debug controls are allow-listed, targeted, session-scoped, and never tick input.
#[cfg(any(debug_assertions, test))]
use crate::debug_console::PlayerControl;
#[cfg(any(debug_assertions, test))]
const CONTROL_PREFIX: &[u8; 3] = b"VD1";
#[cfg(any(debug_assertions, test))]
const CONTROL_HEADER: usize = 3 + 8 + 4 + 8 + 1;
#[cfg(any(debug_assertions, test))]
const CONTROL_MAX_PACKET: usize = CONTROL_HEADER + 24;
#[cfg(any(debug_assertions, test))]
const CONTROL_PENDING: usize = 16;
#[cfg(any(debug_assertions, test))]
const PEER_POSE_MAX_AGE: Duration = Duration::from_secs(5);

#[cfg(any(debug_assertions, test))]
fn encode_control(manifest: u64, actor: u32, sequence: u64, control: PlayerControl) -> Option<Vec<u8>> {
    let mut packet = CONTROL_PREFIX.to_vec();
    packet.extend_from_slice(&manifest.to_le_bytes());
    packet.extend_from_slice(&actor.to_le_bytes());
    packet.extend_from_slice(&sequence.to_le_bytes());
    match control {
        PlayerControl::ToggleFly => packet.push(1),
        PlayerControl::Teleport(feet) if feet.is_finite() => {
            packet.push(2);
            for v in feet.to_array() { packet.extend_from_slice(&v.to_le_bytes()); }
        }
        PlayerControl::TeleportNear { feet, heading } if feet.is_finite() && heading.is_finite()
            && heading.length_squared().is_finite() && heading.length_squared() > 0.01 => {
            packet.push(3);
            for v in feet.to_array().into_iter().chain(heading.to_array()) { packet.extend_from_slice(&v.to_le_bytes()); }
        }
        _ => return None,
    }
    Some(packet)
}

#[cfg(any(debug_assertions, test))]
fn decode_control(manifest: u64, actor: u32, sender_actor: u32, packet: &[u8]) -> Option<(u64, PlayerControl)> {
    // Sender identity comes from the authenticated EOS transport, not bytes.
    if sender_actor != 0 || actor == 0 || !packet.starts_with(CONTROL_PREFIX)
        || !(CONTROL_HEADER..=CONTROL_MAX_PACKET).contains(&packet.len()) { return None; }
    if u64::from_le_bytes(packet[3..11].try_into().ok()?) != manifest
        || u32::from_le_bytes(packet[11..15].try_into().ok()?) != actor { return None; }
    let sequence = u64::from_le_bytes(packet[15..23].try_into().ok()?);
    let vec = |offset: usize| -> Option<Vec3> {
        let v = |offset: usize| -> Option<f32> {
            let value = f32::from_le_bytes(packet.get(offset..offset + 4)?.try_into().ok()?);
            value.is_finite().then_some(value)
        };
        Some(Vec3::new(v(offset)?, v(offset + 4)?, v(offset + 8)?))
    };
    let control = match (packet[23], packet.len() - CONTROL_HEADER) {
        (1, 0) => PlayerControl::ToggleFly,
        (2, 12) => PlayerControl::Teleport(vec(CONTROL_HEADER)?),
        (3, 24) => {
            let feet = vec(CONTROL_HEADER)?;
            let heading = vec(CONTROL_HEADER + 12)?;
            if !heading.length_squared().is_finite() || heading.length_squared() <= 0.01 { return None; }
            PlayerControl::TeleportNear { feet, heading }
        }
        _ => return None,
    };
    Some((sequence, control))
}

/// Exact roster identifiers are available through #1, #2, ...; duplicate
/// nickname matching never silently selects one player. No visual puppet is listed.
#[cfg(any(debug_assertions, test))]
fn resolve_player_index(names: &[String], query: &str) -> Result<u32, &'static str> {
    let query = query.trim();
    if let Some(number) = query.strip_prefix('#') {
        if let Ok(index) = number.parse::<usize>() {
            return index.checked_sub(1).filter(|index| *index < names.len())
                .map(|index| index as u32).ok_or("Нет игрока с таким номером. См. /players");
        }
    }
    let folded = query.to_lowercase();
    let mut matches = names.iter().enumerate().filter(|(_,name)| name.to_lowercase() == folded);
    let Some((index,_)) = matches.next() else { return Err("Игрок не найден. См. /players"); };
    if matches.next().is_some() { return Err("Имя неоднозначно; используйте #номер из /players"); }
    Ok(index as u32)
}

const GAME_WIRE_VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "+wire5");
const INPUT_HEADER: usize = 3 + 8 + 4 + 8 + 8 + 4 + 4;
const MAX_INPUT: usize = 64 * 1024;
const GAME_CHUNK: usize = MAX_PACKET - INPUT_HEADER;
const GRANT_HEADER: usize = INPUT_HEADER + 1;
const GRANT_CHUNK: usize = MAX_PACKET - GRANT_HEADER;
const MAX_ROUND: usize = 4 * (MAX_INPUT + 5);
const HOST_ROUND_TIMEOUT: Duration = Duration::from_secs(8);
const HOST_FIRST_ROUND_TIMEOUT: Duration = Duration::from_secs(30);

// Host-issued round input is the sole commit authority. Stable actor IDs
// are encoded explicitly; no client infers the roster from arrival order.
fn encode_round(mask: u8, batch: &BTreeMap<u32, Input<Vec<u8>>>) -> Option<Vec<u8>> {
    if mask & 1 == 0 || mask & !0x0f != 0 || batch.len() != mask.count_ones() as usize { return None; }
    let mut bytes = Vec::new();
    for (&actor, input) in batch {
        if actor >= 4 || mask & (1 << actor) == 0 || input.commands.len() != 1 { return None; }
        let payload = &input.commands[0];
        if !(1..=MAX_INPUT).contains(&payload.len()) { return None; }
        bytes.push(actor as u8);
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(payload);
    }
    Some(bytes)
}

fn decode_round(mask: u8, mut bytes: &[u8], hash: u64) -> Option<BTreeMap<u32, Input<Vec<u8>>>> {
    if mask & 1 == 0 || mask & !0x0f != 0 || bytes.len() > MAX_ROUND { return None; }
    let mut batch = BTreeMap::new();
    for actor in 0..4 {
        if mask & (1 << actor) == 0 { continue; }
        if *bytes.first()? != actor as u8 { return None; }
        let size = u32::from_le_bytes(bytes.get(1..5)?.try_into().ok()?) as usize;
        if !(1..=MAX_INPUT).contains(&size) { return None; }
        let payload = bytes.get(5..5+size)?.to_vec();
        bytes = bytes.get(5+size..)?;
        batch.insert(actor, Input { previous_hash: hash, commands: vec![payload] });
    }
    bytes.is_empty().then_some(batch)
}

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
    /// Latest fully applied canonical checkpoint, independent of proposal sequence.
    confirmed_tick: u64,
    observations: Vec<crate::sim_worker::ObservedTarget>,
    rail_mode: vi_machines::rail_geometry::RailMode,
    command: TickCommand,
    pose: PeerPose,
}

// Latest-only, bounded cosmetic mailboxes. The game packet channel stays independent.
type PoseOutbox = Arc<Mutex<Option<Vec<u8>>>>;
type PoseInbox = Arc<Mutex<BTreeMap<String, (u64, VisualPose)>>>;
type GameplayWire = (Vec<String>, Vec<u8>);
type Membership = Arc<Mutex<u8>>;

const VOICE_QUEUE: usize = 24;
type VoiceInbox = (u32, VoiceFrame, Instant);

pub(crate) struct SessionBridge {
    pub roster: Vec<String>,
    local_id: String,
    outgoing: Receiver<GameplayWire>,
    present: Membership,
    active: Membership,
    incoming: Sender<(String, Vec<u8>)>,
    chat_outgoing: Receiver<Vec<u8>>,
    chat_incoming: SyncSender<(String, Vec<u8>)>,
    #[cfg(any(debug_assertions, test))]
    control_outgoing: Receiver<(String, Vec<u8>)>,
    #[cfg(any(debug_assertions, test))]
    control_incoming: SyncSender<(String, Vec<u8>)>,
    pose_outgoing: PoseOutbox,
    pose_incoming: PoseInbox,
    pose_manifest: u64,
    voice_outgoing: Receiver<(VoiceFrame, Instant)>,
    voice_incoming: SyncSender<VoiceInbox>,
    voice_rates: Mutex<[(Instant, f32); 4]>,
}
impl SessionBridge {
    // The EOS roster describes transport reachability, not simulation
    // membership. A returning player does not re-enter an old lockstep.
    pub fn update_presence(&self, members: &[String]) {
        let mask = self.roster.iter().enumerate().fold(0u8, |mask, (i, id)| {
            if members.contains(id) { mask | (1 << i) } else { mask }
        });
        *self.present.lock().unwrap_or_else(|e| e.into_inner()) = mask;
    }

    pub fn pump(&self, client: &mut crate::eos::LobbyClient) -> Result<()> {
        for _ in 0..96 {
            match self.outgoing.try_recv() {
                Ok((peers, packet)) => {
                    let host = self.roster.first() == Some(&self.local_id);
                    for peer in peers {
                        if peer == self.local_id { continue; }
                        if let Err(error) = client.send(&peer, &packet) {
                            if !host { return Err(error); }
                            // The host retires failed/missing peers at the next
                            // barrier instead of ending every healthy player's game.
                            log::warn!("Gameplay send to {peer} failed: {error:#}");
                        }
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(anyhow!("Game session ended")),
            }
        }
        let active = *self.active.lock().unwrap_or_else(|e| e.into_inner());
        let present = *self.present.lock().unwrap_or_else(|e| e.into_inner());
        let reachable = |id: &String| self.roster.iter().position(|peer| peer == id)
            .is_some_and(|i| (active & present) & (1 << i) != 0);
        // Give gameplay packets priority. Text has its own bounded queue and
        // does not block the simulation transport when the UI is slow.
        for _ in 0..8 {
            match self.chat_outgoing.try_recv() {
                Ok(packet) => {
                    for peer in self.roster.iter().filter(|id| *id != &self.local_id && reachable(id)) {
                        if let Err(error) = client.send(peer, &packet) {
                            log::warn!("Could not send game chat: {error:#}");
                        }
                    }
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
        #[cfg(any(debug_assertions, test))]
        for _ in 0..4 {
            match self.control_outgoing.try_recv() {
                Ok((peer, packet)) => {
                    // Host-only, exact target, no broadcast.
                    if self.roster.first() == Some(&self.local_id) && reachable(&peer) && peer != self.local_id {
                        if let Err(error) = client.send(&peer, &packet) { log::warn!("Debug player control send failed: {error:#}"); }
                    }
                }
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
        // Send at most the latest cosmetic snapshot after authoritative packets.
        let visual = self.pose_outgoing.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(packet) = visual {
            for peer in self.roster.iter().filter(|id| *id != &self.local_id && reachable(id)) {
                if let Err(error) = client.send_visual(peer, &packet) { log::debug!("Visual pose send failed: {error:#}"); }
            }
        }
        for _ in 0..96 {
            let Some((sender, packet)) = client.receive()? else { break };
            if !reachable(&sender) || sender == self.local_id { continue; }
            if packet.starts_with(GAME_PREFIX) || packet.starts_with(GRANT_PREFIX) {
                self.incoming.send((sender, packet)).context("Game session ended")?;
            } else if packet.starts_with(CHAT_PREFIX) && packet.len() <= CHAT_HEADER + MAX_CHAT_BYTES {
                // A flooded or departed chat receiver must not block gameplay.
                let _ = self.chat_incoming.try_send((sender, packet));
            } else {
                // In release this independent debug wire has no receiver at all.
                #[cfg(any(debug_assertions, test))]
                if self.roster.first() == Some(&sender) && packet.starts_with(CONTROL_PREFIX)
                    && packet.len() <= CONTROL_MAX_PACKET
                {
                    let _ = self.control_incoming.try_send((sender, packet));
                }
            }
        }
        // Drain the separate unreliable visual channel only after reliable packets.
        for _ in 0..16 {
            let (sender,packet) = match client.receive_visual() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                Err(error) => { log::debug!("Visual pose receive failed: {error:#}"); break; }
            };
            if sender == self.local_id || !reachable(&sender) { continue; }
            let Some((sequence,pose)) = peer_pose::decode(self.pose_manifest,&packet) else { continue };
            let mut inbox = self.pose_incoming.lock().unwrap_or_else(|e| e.into_inner());
            if inbox.get(&sender).is_none_or(|(old,_)| sequence > *old) {
                inbox.insert(sender,(sequence,pose));
            }
        }
        for _ in 0..6 {
            let Ok((frame, captured)) = self.voice_outgoing.try_recv() else { break };
            if captured.elapsed() > voice::MAX_AGE { continue; }
            let packet = frame.encode(self.pose_manifest);
            for peer in self.roster.iter().filter(|id| *id != &self.local_id && reachable(id)) {
                let _ = client.send_voice(peer, &packet);
            }
        }
        for _ in 0..VOICE_QUEUE {
            let Ok(Some((sender, packet))) = client.receive_voice() else { break };
            if sender == self.local_id || !reachable(&sender) { continue; }
            let Some(actor) = self.roster.iter().position(|peer| *peer == sender) else { continue };
            let Some(frame) = VoiceFrame::decode(self.pose_manifest, &packet) else { continue };
            let now = Instant::now();
            let mut rates = self.voice_rates.lock().unwrap_or_else(|e| e.into_inner());
            let (last, tokens) = &mut rates[actor];
            // 20 ms frames, with extra capacity for worker scheduling and network jitter.
            *tokens = (*tokens + now.saturating_duration_since(*last).as_secs_f32() * 60.0).min(8.0);
            *last = now;
            if *tokens < 1.0 { continue; }
            *tokens -= 1.0;
            let _ = self.voice_incoming.try_send((actor as u32, frame, now));
        }
        Ok(())
    }
}

struct PendingPacket { hash: u64, size: usize, bytes: Vec<u8> }
struct PendingGrant { round: TickId, hash: u64, mask: u8, size: usize, bytes: Vec<u8> }
pub(crate) struct GameSession {
    pub local_actor: u32,
    pub poses: BTreeMap<u32, PeerPose>,
    pub names: Vec<String>,
    visual_poses: BTreeMap<u32, PoseTrack>,
    pose_outgoing: PoseOutbox,
    pose_incoming: PoseInbox,
    pose_sequence: u64,
    next_pose_at: Instant,
    voice_outgoing: SyncSender<(VoiceFrame, Instant)>,
    voice_incoming: Receiver<VoiceInbox>,
    #[cfg(any(debug_assertions, test))]
    puppet: Option<peer_pose::DebugPuppet>,
    #[cfg(any(debug_assertions, test))]
    control_outgoing: SyncSender<(String, Vec<u8>)>,
    #[cfg(any(debug_assertions, test))]
    control_incoming: Receiver<(String, Vec<u8>)>,
    #[cfg(any(debug_assertions, test))]
    control_sequence: u64,
    #[cfg(any(debug_assertions, test))]
    last_control_sequence: Option<u64>,
    #[cfg(any(debug_assertions, test))]
    control_send_rate: ChatRate,
    #[cfg(any(debug_assertions, test))]
    control_receive_rate: ChatRate,
    #[cfg(any(debug_assertions, test))]
    peer_pose_at: BTreeMap<u32, Instant>,
    roster: Vec<String>,
    manifest_id: u64,
    barrier: Lockstep<Vec<u8>>,
    active_mask: u8,
    retired_pending: u8,
    roster_changed: bool,
    closing: bool,
    present: Membership,
    active: Membership,
    grants: BTreeMap<TickId, PendingGrant>,
    outgoing: Sender<GameplayWire>,
    incoming: Receiver<(String, Vec<u8>)>,
    chat_outgoing: SyncSender<Vec<u8>>,
    chat_incoming: Receiver<(String, Vec<u8>)>,
    chat_rates: BTreeMap<u32, ChatRate>,
    local_chat: VecDeque<(String, String)>,
    partial: BTreeMap<(u64, u32), PendingPacket>,
    // Immutable serialized proposals; one sequence per world round, bounded.
    local_pending: VecDeque<(TickId, Vec<u8>, bool)>,
    hash_reply: Option<Receiver<StateHashes>>,
    hash: Option<u64>,
    confirmed_tick: TickId,
    confirmed_hashes: BTreeMap<TickId, u64>,
    wait_since: Instant,
    report_since: Instant,
    report_rounds: u32,
    report_ticks: u32,
    report_wait_ms: f64,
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
        let (voice_outgoing, voice_bridge_rx) = mpsc::sync_channel(6);
        let (voice_bridge_tx, voice_incoming) = mpsc::sync_channel(VOICE_QUEUE);
        #[cfg(any(debug_assertions, test))]
        let (control_outgoing, control_bridge_rx) = mpsc::sync_channel(CONTROL_PENDING);
        #[cfg(any(debug_assertions, test))]
        let (control_bridge_tx, control_incoming) = mpsc::sync_channel(CONTROL_PENDING);
        let active_mask = (1u8 << roster.len()) - 1;
        let present = Arc::new(Mutex::new(active_mask));
        let active = Arc::new(Mutex::new(active_mask));
        let pose_outgoing = PoseOutbox::default();
        let pose_incoming = PoseInbox::default();
        let bridge = SessionBridge {
            roster: roster.clone(), local_id: snapshot.local_id.clone(), outgoing: bridge_rx, incoming: bridge_tx,
            present: present.clone(), active: active.clone(),
            chat_outgoing: chat_bridge_rx, chat_incoming: chat_bridge_tx,
            #[cfg(any(debug_assertions, test))]
            control_outgoing: control_bridge_rx,
            #[cfg(any(debug_assertions, test))]
            control_incoming: control_bridge_tx,
            pose_outgoing: pose_outgoing.clone(), pose_incoming: pose_incoming.clone(), pose_manifest: manifest.id,
            voice_outgoing: voice_bridge_rx, voice_incoming: voice_bridge_tx,
            voice_rates: Mutex::new([(Instant::now(), 8.0); 4]),
        };
        let names = roster.iter().enumerate().map(|(index, id)| {
            let name = snapshot.members.iter().position(|member| member == id)
                .and_then(|i| snapshot.member_names.get(i)).map(String::as_str).unwrap_or_default();
            chat_nickname(name, index)
        }).collect();
        let session = Self {
            local_actor, poses: BTreeMap::new(), names, roster, manifest_id: manifest.id, barrier,
            active_mask, retired_pending: 0, roster_changed: false, closing: false, present, active, grants: BTreeMap::new(),
            visual_poses: BTreeMap::new(), pose_outgoing, pose_incoming, pose_sequence: 0, next_pose_at: Instant::now(),
            voice_outgoing, voice_incoming,
            #[cfg(any(debug_assertions, test))]
            puppet: None,
            #[cfg(any(debug_assertions, test))]
            control_outgoing,
            #[cfg(any(debug_assertions, test))]
            control_incoming,
            #[cfg(any(debug_assertions, test))]
            control_sequence: 0,
            #[cfg(any(debug_assertions, test))]
            last_control_sequence: None,
            #[cfg(any(debug_assertions, test))]
            control_send_rate: ChatRate::new(Instant::now()),
            #[cfg(any(debug_assertions, test))]
            control_receive_rate: ChatRate::new(Instant::now()),
            #[cfg(any(debug_assertions, test))]
            peer_pose_at: BTreeMap::new(),
            outgoing, incoming, chat_outgoing, chat_incoming, chat_rates: BTreeMap::new(), local_chat: VecDeque::new(),
            partial: BTreeMap::new(), local_pending: VecDeque::new(),
            hash_reply: None, hash: None, confirmed_tick: TickId::ZERO, confirmed_hashes: BTreeMap::new(), wait_since: Instant::now(),
            report_since: Instant::now(), report_rounds: 0, report_ticks: 0, report_wait_ms: 0.0,
        };
        Ok((session, bridge))
    }
    pub fn player_count(&self) -> usize { self.active_mask.count_ones() as usize }

    pub(crate) fn voice_session(&self) -> Option<u64> {
        (!self.closing && self.player_count() > 1).then_some(self.manifest_id)
    }

    pub(crate) fn send_voice(&self, frame: VoiceFrame, captured: Instant) {
        if self.voice_session().is_some() {
            let _ = self.voice_outgoing.try_send((frame, captured));
        }
    }

    pub(crate) fn drain_voice(&self) -> Vec<(u32, Vec3, VoiceFrame)> {
        let mut frames = Vec::new();
        for _ in 0..VOICE_QUEUE {
            let Ok((actor, frame, received)) = self.voice_incoming.try_recv() else { break };
            if self.closing || !self.actor_active(actor) || received.elapsed() > voice::MAX_AGE { continue; }
            if let Some(pose) = self.poses.get(&actor) {
                frames.push((actor, pose.feet, frame));
            }
        }
        frames
    }
    pub fn take_roster_changed(&mut self) -> bool { std::mem::take(&mut self.roster_changed) }
    pub(crate) fn set_closing(&mut self, closing: bool) { self.closing = closing; }

    pub(crate) fn actor_active(&self, actor: u32) -> bool {
        actor < 4 && self.active_mask & (1 << actor) != 0
    }

    fn retire(&mut self, actor: u32) {
        if actor == 0 || !self.actor_active(actor) || !self.barrier.retire_actor(actor) { return; }
        self.active_mask &= !(1 << actor);
        self.retired_pending |= 1 << actor;
        self.roster_changed = true;
        if self.local_chat.len() == MAX_CHAT_PENDING { self.local_chat.pop_front(); }
        self.local_chat.push_back(("Система".into(), format!("{} покинул текущий матч", self.names[actor as usize])));
        self.partial.retain(|(_, id), _| *id != actor);
        self.poses.remove(&actor);
        self.visual_poses.remove(&actor);
        #[cfg(any(debug_assertions, test))]
        self.peer_pose_at.remove(&actor);
        *self.active.lock().unwrap_or_else(|e| e.into_inner()) = self.active_mask;
        log::warn!("Retired actor {actor}; active mask={:#06b}", self.active_mask);
    }

    #[cfg(any(debug_assertions, test))]
    pub fn resolve_debug_player(&self, query: &str) -> Result<u32, &'static str> {
        let actor = resolve_player_index(&self.names, query)?;
        self.actor_active(actor).then_some(actor).ok_or("Игрок уже покинул матч")
    }

    /// The latest accepted lockstep pose, never an extrapolated visual snapshot
    /// or debug puppet. Refuse stale positions instead of teleporting blindly.
    #[cfg(any(debug_assertions, test))]
    pub fn debug_authoritative_pose(&self, actor: u32, now: Instant) -> Option<&PeerPose> {
        let received = self.peer_pose_at.get(&actor)?;
        if now.saturating_duration_since(*received) > PEER_POSE_MAX_AGE { return None; }
        self.poses.get(&actor)
    }

    #[cfg(any(debug_assertions, test))]
    pub fn send_player_control(&mut self, actor: u32, control: PlayerControl) -> Result<(), &'static str> {
        if self.local_actor != 0 { return Err("Управлять другими игроками может только хост"); }
        if actor == self.local_actor { return Err("Локальная команда не отправляется по сети"); }
        if !self.actor_active(actor) { return Err("Игрок уже покинул матч"); }
        let peer = self.roster.get(actor as usize).ok_or("Игрок не найден")?.clone();
        let sequence = self.control_sequence;
        let packet = encode_control(self.manifest_id, actor, sequence, control).ok_or("Некорректная команда игрока")?;
        if !self.control_send_rate.allow(Instant::now()) { return Err("Слишком много команд; попробуйте чуть позже"); }
        match self.control_outgoing.try_send((peer, packet)) {
            Ok(()) => { self.control_sequence = sequence.saturating_add(1); Ok(()) }
            Err(TrySendError::Full(_)) => Err("Очередь команд заполнена; попробуйте позже"),
            Err(TrySendError::Disconnected(_)) => Err("Сетевая сессия завершена"),
        }
    }

    #[cfg(any(debug_assertions, test))]
    pub fn drain_player_controls(&mut self) -> Vec<PlayerControl> {
        let mut controls = Vec::new();
        for _ in 0..CONTROL_PENDING {
            let Ok((sender, packet)) = self.control_incoming.try_recv() else { break };
            if self.roster.first() != Some(&sender) { continue; }
            let Some((sequence, control)) = decode_control(self.manifest_id, self.local_actor, 0, &packet) else { continue };
            if self.last_control_sequence.is_some_and(|last| sequence <= last) { continue; }
            self.last_control_sequence = Some(sequence);
            if self.control_receive_rate.allow(Instant::now()) { controls.push(control); }
        }
        controls
    }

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
            if actor == self.local_actor || !self.actor_active(actor) { continue; }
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
        if self.player_count() > 1 {
            *self.pose_outgoing.lock().unwrap_or_else(|e| e.into_inner()) = Some(packet);
        }
    }

    pub fn poll_visual(&mut self, now: Instant) {
        let packets = std::mem::take(&mut *self.pose_incoming.lock().unwrap_or_else(|e| e.into_inner()));
        for (sender, (sequence,pose)) in packets {
            let Some(actor) = self.roster.iter().position(|id| id == &sender).map(|i| i as u32) else { continue };
            if actor == self.local_actor || !self.actor_active(actor) { continue; }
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
            if actor == self.local_actor || !self.actor_active(actor) { continue; }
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

    fn checked_input(bytes: &[u8]) -> Result<(PeerPose, TickRequest)> {
        let input: GameInput = serde_json::from_slice(bytes).context("Invalid network command")?;
        ensure!(input.version == GAME_WIRE_VERSION, "Different game protocol versions (+wire5 required)");
        ensure!(input.pose.valid(), "Invalid player pose");
        let mut request = input.command.to_request();
        ensure!(input.observations.len() <= 256, "Too many observed targets");
        request.network_observations = Some(input.observations);
        // Keep the legacy recording format unchanged; rail mode is an explicit
        // network control in wire5 so corner/straight actions survive normalization.
        request.controls.rail_mode = input.rail_mode;
        ensure!(request.eye.is_finite() && request.focus.is_finite() && request.look.is_finite(), "Invalid player input");
        request.paused = false;
        request.budget = Some(vi_sim::SimBudget::default());
        request.day_night_cycle = true;
        request.ship_fraction = None;
        request.send_rocket = false;
        request.grant_progression = false;
        #[cfg(any(debug_assertions, test))]
        ensure!(!request.inventory_actions.iter().any(|action| matches!(action, crate::tools::InventoryAction::Debug(_))),
            "Debug command is not valid multiplayer input");
        Ok((input.pose, request))
    }

    fn receive_input(&mut self, actor: u32, data: &[u8]) -> Result<()> {
        if data.len() < INPUT_HEADER || !data.starts_with(GAME_PREFIX) { return Ok(()); }
        let number = |a: usize| u64::from_le_bytes(data[a..a+8].try_into().unwrap());
        let short = |a: usize| u32::from_le_bytes(data[a..a+4].try_into().unwrap());
        if number(3) != self.manifest_id { return Ok(()); }
        ensure!(short(11) == NETWORK_SIMULATION_RULES_VERSION, "Incompatible simulation rules");
        let round = number(15);
        let hash = number(23);
        let size = short(31) as usize;
        let offset = short(35) as usize;
        let next = self.barrier.next_tick().0;
        if round < next { return Ok(()); }
        ensure!(round < next.saturating_add(MAX_PREDICTED_ROUNDS as u64), "Peer advanced beyond the input window");
        ensure!((1..=MAX_INPUT).contains(&size) && offset < size && data.len() > INPUT_HEADER
            && data.len() - INPUT_HEADER <= size - offset && data.len() <= MAX_PACKET, "Invalid game input size");
        let entry = self.partial.entry((round, actor)).or_insert_with(|| PendingPacket { hash, size, bytes: Vec::new() });
        ensure!(entry.hash == hash && entry.size == size && entry.bytes.len() == offset, "Invalid ordered game input");
        entry.bytes.extend_from_slice(&data[INPUT_HEADER..]);
        if entry.bytes.len() == size {
            let entry = self.partial.remove(&(round, actor)).unwrap();
            let wire: GameInput = serde_json::from_slice(&entry.bytes).context("Invalid network proposal")?;
            self.check_reported_hash(actor, TickId(round), TickId(wire.confirmed_tick), entry.hash)?;
            Self::checked_input(&entry.bytes)?;
            // This proposal can be several steps ahead of the checkpoint.
            // The hash was checked against its precise confirmed tick above.
            self.barrier.submit(TickId(round), actor, Input { previous_hash: 0, commands: vec![entry.bytes] })
                .map_err(|error| anyhow!("Network input rejected: {error:?}"))?;
        }
        Ok(())
    }

    fn check_reported_hash(&self, actor: u32, sequence: TickId, checkpoint: TickId, hash: u64) -> Result<()> {
        ensure!(checkpoint < sequence && sequence.0 - checkpoint.0 <= MAX_PREDICTED_ROUNDS as u64,
            "Invalid proposal checkpoint");
        let expected = self.confirmed_hashes.get(&checkpoint).context("Unknown confirmed checkpoint")?;
        ensure!(*expected == hash, "Desync isolated at checkpoint {}: actor {actor}, host={expected:016x}, peer={hash:016x}", checkpoint.0);
        Ok(())
    }

    // Only the authenticated host may issue a grant. Untrusted peer frames
    // never directly advance a guest's simulation.
    fn receive_grant(&mut self, data: &[u8]) -> Result<()> {
        if data.len() <= GRANT_HEADER || !data.starts_with(GRANT_PREFIX) { return Ok(()); }
        let number = |a: usize| u64::from_le_bytes(data[a..a+8].try_into().unwrap());
        let short = |a: usize| u32::from_le_bytes(data[a..a+4].try_into().unwrap());
        if number(3) != self.manifest_id { return Ok(()); }
        ensure!(short(11) == NETWORK_SIMULATION_RULES_VERSION, "Incompatible simulation rules");
        let round = TickId(number(15));
        if round < self.barrier.next_tick() { return Ok(()); }
        ensure!(round.0 < self.barrier.next_tick().0.saturating_add(MAX_PREDICTED_ROUNDS as u64),
            "Host grant advanced beyond prediction window");
        let hash = number(23);
        let size = short(31) as usize;
        let offset = short(35) as usize;
        let mask = data[39];
        ensure!(mask & 1 != 0 && mask & !self.active_mask == 0, "Invalid host roster");
        ensure!(mask & (1 << self.local_actor) != 0, "Хост исключил этот клиент из матча: рассинхронизация или потеря связи");
        ensure!((1..=MAX_ROUND).contains(&size) && offset < size && data.len() <= MAX_PACKET
            && data.len() - GRANT_HEADER <= size - offset, "Invalid grant size");
        let grant = self.grants.entry(round).or_insert_with(|| PendingGrant { round, hash, mask, size, bytes: Vec::new() });
        ensure!(grant.round == round && grant.hash == hash && grant.mask == mask && grant.size == size &&
            grant.bytes.len() == offset, "Invalid ordered host grant");
        grant.bytes.extend_from_slice(&data[GRANT_HEADER..]);
        Ok(())
    }

    fn receive(&mut self, peer: String, data: Vec<u8>) -> Result<()> {
        let Some(actor) = self.roster.iter().position(|id| id == &peer).map(|i| i as u32) else { return Ok(()) };
        if !self.actor_active(actor) || actor == self.local_actor { return Ok(()); }
        if self.local_actor == 0 {
            if let Err(error) = self.receive_input(actor, &data) {
                log::warn!("Retiring invalid multiplayer actor {actor}: {error:#}");
                self.retire(actor);
            }
            Ok(())
        } else if actor == 0 {
            self.receive_grant(&data)
        } else {
            Ok(())
        }
    }

    fn host_batch(&mut self, hash: u64) -> Result<Option<BTreeMap<u32, Input<Vec<u8>>>>> {
        let present = *self.present.lock().unwrap_or_else(|e| e.into_inner());
        for actor in 1..self.roster.len() as u32 {
            if self.actor_active(actor) && present & (1 << actor) == 0 { self.retire(actor); }
        }
        let timeout = if self.barrier.next_tick() == TickId(1) { HOST_FIRST_ROUND_TIMEOUT } else { HOST_ROUND_TIMEOUT };
        if self.wait_since.elapsed() >= timeout {
            for actor in self.barrier.missing_actors() {
                if actor != 0 { self.retire(actor); }
            }
        }
        let round = self.barrier.next_tick();
        let Some(mut batch) = self.barrier.take_ready(0).map_err(|error| anyhow!("Host barrier failed: {error:?}"))? else { return Ok(None) };
        // Proposals carry independently checked checkpoint hashes. Only the
        // host adds the exact previous world hash to the canonical grant.
        for input in batch.values_mut() { input.previous_hash = hash; }
        let bytes = encode_round(self.active_mask, &batch).context("Invalid host grant batch")?;
        // Notify retired but still reachable peers once, so they can return to
        // their menu. No retired player receives subsequent gameplay grants.
        let recipients = self.roster.iter().enumerate()
            .filter(|(index, _)| *index != 0 && (self.active_mask | self.retired_pending) & present & (1 << index) != 0)
            .map(|(_, id)| id.clone()).collect::<Vec<_>>();
        self.retired_pending = 0;
        if !recipients.is_empty() {
            for (index, chunk) in bytes.chunks(GRANT_CHUNK).enumerate() {
                let mut packet = GRANT_PREFIX.to_vec();
                packet.extend_from_slice(&self.manifest_id.to_le_bytes());
                packet.extend_from_slice(&NETWORK_SIMULATION_RULES_VERSION.to_le_bytes());
                packet.extend_from_slice(&round.0.to_le_bytes());
                packet.extend_from_slice(&hash.to_le_bytes());
                packet.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                packet.extend_from_slice(&((index * GRANT_CHUNK) as u32).to_le_bytes());
                packet.push(self.active_mask);
                packet.extend_from_slice(chunk);
                self.outgoing.send((recipients.clone(), packet)).context("EOS transport stopped")?;
            }
        }
        Ok(Some(batch))
    }

    fn guest_batch(&mut self, hash: u64) -> Result<Option<BTreeMap<u32, Input<Vec<u8>>>>> {
        let round = self.barrier.next_tick();
        if self.grants.get(&round).is_none_or(|grant| grant.bytes.len() != grant.size) { return Ok(None); }
        let grant = self.grants.remove(&round).unwrap();
        ensure!(grant.hash == hash, "Рассинхронизация этого клиента: host={:016x}, local={:016x}", grant.hash, hash);
        ensure!(grant.mask & !self.active_mask == 0, "Host cannot restore retired actors");
        let batch = decode_round(grant.mask, &grant.bytes, hash).context("Invalid canonical round")?;
        for actor in 1..self.roster.len() as u32 {
            if self.actor_active(actor) && grant.mask & (1 << actor) == 0 { self.retire(actor); }
        }
        // Do NOT store speculative proposals in the guest barrier. Only
        // authenticated host inputs may commit, including a corrected command.
        for (&actor, input) in &batch {
            self.barrier.submit(grant.round, actor, input.clone())
                .map_err(|error| anyhow!("Host grant rejected: {error:?}"))?;
        }
        self.barrier.take_ready(hash).map_err(|error| anyhow!("Host grant rejected: {error:?}"))
    }

    // The worker never saves speculative state. The accepted round is
    // submitted immediately; proposals waiting for a grant are not accepted.
    pub fn save_boundary(&self) -> bool { true }

    pub fn finish_accepted_round(&mut self, worker: &mut SimWorker) -> Result<bool> {
        Ok(!worker.busy())
    }

    fn collect_confirmed_hash(&mut self, worker: &mut SimWorker) -> Result<bool> {
        if self.hash_reply.is_none() && self.hash.is_none() {
            self.hash_reply = Some(worker.request_state_hashes()?);
        }
        if let Some(reply) = self.hash_reply.as_ref() {
            let hashes = match reply.try_recv() {
                Ok(hashes) => hashes,
                Err(TryRecvError::Empty) => return Ok(false),
                Err(TryRecvError::Disconnected) => return Err(anyhow!("Simulation hash worker stopped")),
            };
            self.hash = Some(hashes.total);
            self.confirmed_tick = hashes.tick;
            self.confirmed_hashes.insert(hashes.tick, hashes.total);
            // At most eight unconfirmed actions; retain extra history for
            // packets queued during a local simulation step.
            self.confirmed_hashes.retain(|tick, _| tick.0.saturating_add(2 * MAX_PREDICTED_ROUNDS as u64) >= hashes.tick.0);
            self.hash_reply = None;
        }
        Ok(self.hash.is_some())
    }

    pub fn service(&mut self, worker: &mut SimWorker) -> Result<()> {
        // A guest may already report the hash of the current in-flight host
        // grant. Drain transport only once the real worker hash is available.
        if self.closing || worker.busy() || !self.collect_confirmed_hash(worker)? { return Ok(()); }
        for _ in 0..256 {
            match self.incoming.try_recv() {
                Ok((peer, bytes)) => self.receive(peer, bytes)?,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(anyhow!("Сетевая сессия завершена")),
            }
        }
        if self.local_pending.is_empty() { return Ok(()); }
        let round = self.barrier.next_tick();
        let hash = self.hash.unwrap();
        let batch = if self.local_actor == 0 { self.host_batch(hash)? } else { self.guest_batch(hash)? };
        if let Some(batch) = batch {
            let (sequence, proposal, predicted) = self.local_pending.pop_front().context("Missing local proposal")?;
            ensure!(sequence == round, "Invalid local proposal acknowledgement");
            let accepted_local = batch.get(&self.local_actor).context("Local actor is no longer active")?;
            if accepted_local.commands.as_slice() != [proposal] {
                log::debug!("Host corrected local proposal {}", sequence.0);
            }
            self.report_rounds += 1;
            self.report_ticks += 1;
            self.report_wait_ms += self.wait_since.elapsed().as_secs_f64() * 1000.0;
            let report_elapsed = self.report_since.elapsed().as_secs_f64();
            if report_elapsed >= 2.0 {
                log::info!("multiplayer grants: {:.1} shared world ticks/s, {:.1}ms mean wait, {} active actors, {} pending local",
                    self.report_ticks as f64 / report_elapsed,
                    self.report_wait_ms / self.report_rounds as f64, self.player_count(), self.local_pending.len());
                self.report_since = Instant::now();
                self.report_rounds = 0;
                self.report_ticks = 0;
                self.report_wait_ms = 0.0;
            }
            let mut requests = Vec::with_capacity(batch.len());
            for (actor, input) in batch {
                ensure!(input.commands.len() == 1, "Invalid network command batch");
                let (pose, request) = Self::checked_input(&input.commands[0])?;
                self.poses.insert(actor, pose);
                #[cfg(any(debug_assertions, test))]
                self.peer_pose_at.insert(actor, Instant::now());
                requests.push((actor, request));
            }
            self.hash_reply = Some(if predicted {
                worker.submit_predicted_batch(requests, sequence, self.local_actor)?
            } else {
                worker.submit_network_batch(requests)?
            });
            self.wait_since = Instant::now();
        } else if self.local_actor != 0 {
            let timeout = if round == TickId(1) { SESSION_TIMEOUT } else { ROUND_TIMEOUT };
            ensure!(self.wait_since.elapsed() < timeout, "Хост не ответил: сетевая сессия остановлена");
        }
        Ok(())
    }

    pub fn can_submit(&self) -> bool {
        !self.closing && self.hash.is_some() && self.hash_reply.is_none()
            && self.local_pending.len() < MAX_PREDICTED_ROUNDS
    }

    pub fn submit(&mut self, worker: &mut SimWorker, request: &TickRequest, pose: PeerPose,
        observations: Vec<crate::sim_worker::ObservedTarget>) -> Result<()> {
        ensure!(self.can_submit(), "Prediction window is full");
        let round = self.local_pending.back().map_or_else(|| self.confirmed_tick.next(), |(seq, _, _)| seq.next());
        let hash = self.hash.unwrap();
        let bytes = serde_json::to_vec(&GameInput { version: GAME_WIRE_VERSION.into(),
            confirmed_tick: self.confirmed_tick.0, observations, rail_mode: request.controls.rail_mode,
            command: TickCommand::from_request(request), pose })?;
        ensure!((1..=MAX_INPUT).contains(&bytes.len()), "Game input exceeds the protocol limit");
        // Predict the EXACT normalized command sent to the host, not a local
        // Toolbelt with extra unsynchronized inventory or debug state.
        let (_, normalized) = Self::checked_input(&bytes)?;
        // A solo host can commit without a round trip; do not simulate its
        // world twice. Existing predictions must still be reconciled first.
        let predicted = self.local_actor != 0 || self.player_count() > 1 || !self.local_pending.is_empty();
        if predicted { worker.submit_prediction(round, self.local_actor, self.active_mask, normalized)?; }
        if self.local_actor != 0 {
            let host = self.roster[0].clone();
            for (index, chunk) in bytes.chunks(GAME_CHUNK).enumerate() {
                let mut packet = GAME_PREFIX.to_vec();
                packet.extend_from_slice(&self.manifest_id.to_le_bytes());
                packet.extend_from_slice(&NETWORK_SIMULATION_RULES_VERSION.to_le_bytes());
                packet.extend_from_slice(&round.0.to_le_bytes());
                packet.extend_from_slice(&hash.to_le_bytes());
                packet.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                packet.extend_from_slice(&((index * GAME_CHUNK) as u32).to_le_bytes());
                packet.extend_from_slice(chunk);
                self.outgoing.send((vec![host.clone()], packet)).context("EOS transport stopped")?;
            }
        } else {
            self.barrier.submit(round, self.local_actor, Input { previous_hash: 0, commands: vec![bytes.clone()] })
                .map_err(|error| anyhow!("Local input rejected: {error:?}"))?;
        }
        if self.local_pending.is_empty() { self.wait_since = Instant::now(); }
        self.local_pending.push_back((round, bytes, predicted));
        Ok(())
    }
}
