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
        append_ordered(&mut self.bytes, self.manifest.size, offset, data)?;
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

/// Reliable delivery may be retried after a local send failure. Accept exact
/// duplicate/overlapping bytes without appending them twice. EOS guarantees
/// ordered delivery within the reliable channel; a genuine hole is invalid.
fn append_ordered(bytes: &mut Vec<u8>, size: usize, offset: usize, data: &[u8]) -> Result<(), &'static str> {
    let end = offset.checked_add(data.len()).ok_or("Invalid packet offset")?;
    if data.is_empty() || offset > bytes.len() || end > size {
        return Err("Invalid packet offset or size");
    }
    let overlap = (bytes.len() - offset).min(data.len());
    if bytes[offset..offset+overlap] != data[..overlap] {
        return Err("Conflicting duplicate packet bytes");
    }
    bytes.extend_from_slice(&data[overlap..]);
    Ok(())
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
    fn local_proposal_does_not_require_checkpoint_worker_reply() {
        let manifest=Manifest::from_bytes(88,b"world",[0;32]).unwrap();
        let snapshot=crate::eos::LobbySnapshot{local_id:"guest".into(),owner_id:"host".into(),members:vec!["host".into(),"guest".into()],member_names:vec!["Host".into(),"Guest".into()],member_shaders:[2;4],save_name:None,save_revision:None,ready_ids:Vec::new(),running:true};
        let(mut guest,_)=GameSession::new(manifest,&snapshot).unwrap();
        let(_tx,rx)=mpsc::channel();guest.hash=Some(123);guest.round_replies.push_back(rx);assert!(guest.can_submit());
        guest.next_local_proposal=TickId(MAX_PREDICTED_ROUNDS as u64+1);assert!(!guest.can_submit());guest.confirmed_tick=TickId(1);assert!(guest.can_submit());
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
        let mut neutral = request(focus, false);
        neutral.player_capsule.center = focus;
        for material in [a, b] {
            let mut proposal = neutral.clone();
            proposal.inventory_actions.push(InventoryAction::Analyze { material });
            proposal.controls.rail_mode = vi_machines::rail_geometry::RailMode::Corner;
            host.submit(&mut hw, &proposal, pose.clone(), Vec::new()).unwrap();
            let result = finish(&mut hw);
            assert!(!result.confirmed);
            assert_eq!(result.network_actors[0].tools.backpack[&material], 3);
            assert_eq!(result.network_actors[0].tools.rail_mode, vi_machines::rail_geometry::RailMode::Corner);
            let mut guest_proposal = neutral.clone();
            if material == a {
                guest_proposal.inventory_actions.push(InventoryAction::GrantAll { target: Some(0) });
            }
            guest.submit(&mut gw, &guest_proposal, pose.clone(), Vec::new()).unwrap();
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
            assert_eq!(result.network_actors[0].tools.campaign().jetpack, 4);
            assert_eq!(result.network_actors[1].tools.campaign().jetpack, 4);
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
            assert_eq!(result.network_actors[0].tools.campaign().jetpack, 4);
            assert_eq!(result.network_actors[1].tools.campaign().jetpack, 4);
        }
        assert!(host.local_pending.is_empty() && guest.local_pending.is_empty());
        assert_eq!(hw.request_state_hashes().unwrap().recv().unwrap(),
            gw.request_state_hashes().unwrap().recv().unwrap());
        assert!(host.check_reported_hash(1, TickId(3), TickId::ZERO, initial_hash).is_ok());
        assert!(host.check_reported_hash(1, TickId(3), TickId::ZERO, initial_hash ^ 1).is_err());
    }

    #[test]
    fn reliable_retry_keeps_order_and_isolates_failed_recipients() {
        let mut retry = ReliableRetry::default();
        let fail_a = std::cell::Cell::new(true);
        let start = Instant::now();
        let a_attempts = std::cell::Cell::new(0);
        let received = std::cell::RefCell::new(Vec::new());
        let mut send = |peer: &str, data: &[u8]| {
            if peer == "a" { a_attempts.set(a_attempts.get()+1); if fail_a.get() { return false; } }
            received.borrow_mut().push((peer.to_owned(), data.to_vec()));
            true
        };
        retry.enqueue("a", b"1", start, &mut send).unwrap();
        retry.enqueue("b", b"1", start, &mut send).unwrap();
        retry.enqueue("a", b"2", start, &mut send).unwrap();
        retry.enqueue("b", b"2", start, &mut send).unwrap();
        retry.flush(|_| true, 96, start + Duration::from_millis(25), &mut send);
        assert_eq!(a_attempts.get(), 1, "do not hammer a failing recipient on every EOS poll");
        assert_eq!(*received.borrow(), [("b".into(), b"1".to_vec()), ("b".into(), b"2".to_vec())]);
        assert_eq!(retry.peers["a"].bytes, 2);
        fail_a.set(false);
        retry.flush(|_| true, 96, start + RELIABLE_RETRY_INTERVAL, &mut send);
        retry.flush(|_| true, 96, start + RELIABLE_RETRY_INTERVAL, &mut send);
        assert!(retry.peers.is_empty());
        assert_eq!(&received.borrow()[2..], &[("a".into(), b"1".to_vec()), ("a".into(), b"2".to_vec())]);
        fail_a.set(true);
        retry.enqueue("a", b"3", start + RELIABLE_RETRY_INTERVAL, &mut send).unwrap();
        retry.flush(|_| false, 96, start + RELIABLE_RETRY_INTERVAL, &mut send); // departed member releases memory
        assert!(retry.peers.is_empty());
    }

    #[test]
    fn ordered_save_and_round_fragments_tolerate_exact_retries_not_conflicts() {
        let bytes = b"abcdefghij";
        let manifest = Manifest::from_bytes(123, bytes, [0; 32]).unwrap();
        let mut image = Incoming::new(manifest);
        assert_eq!(image.append(0, b"abcd"), Ok(false));
        assert_eq!(image.append(0, b"abcd"), Ok(false));
        assert!(image.append(2, b"X").is_err());
        assert!(image.append(7, b"h").is_err());
        assert_eq!(image.append(2, b"cdef"), Ok(false));
        assert_eq!(image.append(6, b"ghij"), Ok(true));
        assert_eq!(image.into_bytes(), bytes);
        let mut partial = Vec::new();
        append_ordered(&mut partial, 8, 0, b"1234").unwrap();
        append_ordered(&mut partial, 8, 0, b"1234").unwrap();
        assert!(append_ordered(&mut partial, 8, 1, b"X").is_err());
        assert_eq!(partial, b"1234");
    }

    fn fault_snapshot(ids: &[&str], local: &str, owner: &str) -> crate::eos::LobbySnapshot {
        crate::eos::LobbySnapshot { local_id: local.into(), owner_id: owner.into(),
            members: ids.iter().map(|id| (*id).into()).collect(),
            member_names: ids.iter().map(|id| (*id).into()).collect(), member_shaders: [2; 4],
            save_name: None, save_revision: None, ready_ids: Vec::new(), running: true }
    }

    #[test]
    fn start_rejects_duplicate_oversized_or_missing_owner_roster() {
        let manifest = Manifest::from_bytes(92, b"world", [0;32]).unwrap();
        for (ids, local, owner) in [
            (vec!["host", "host"], "host", "host"),
            (vec!["host", "a", "b", "c", "d"], "host", "host"),
            (vec!["a", "b"], "a", "host"), (vec!["host", "a"], "b", "host"),
        ] { assert!(GameSession::new(manifest, &fault_snapshot(&ids, local, owner)).is_err()); }
    }

    // Exercise the production session/worker through in-memory transports, not
    // a mocked simulation. EOS-specific network/driver failures require real
    // clients; this matrix controls delivery and the exact clock of timeouts.
    #[test]
    fn fault_matrix_one_to_four_players_duplicate_commands_and_timeout_survivors_converge() {
        use crate::sim_worker::tests::{finish, request};
        use crate::tools::{InventoryAction, Toolbelt};
        use crate::meteors::MeteorSystem;
        use vi_world::test_util::small_world;

        for count in [1usize, 2, 3, 4] {
            let ids = & ["host", "a", "b", "c"][..count];
            let manifest = Manifest::from_bytes(200 + count as u64, b"world", [0;32]).unwrap();
            let world = small_world(96);
            let focus = world.center() + Vec3::Y * (world.radius() + 16.0);
            let material = world.materials().require("regolith").unwrap();
            let mut sessions = Vec::new();
            let mut bridges = Vec::new();
            let mut workers = Vec::new();
            for id in ids {
                let (session, bridge) = GameSession::new(manifest, &fault_snapshot(ids, id, "host")).unwrap();
                let world = world.simulation_snapshot();
                let sim = vi_sim::GranularSim::new(&world);
                let machines = vi_machines::MachineSystem::new(world.materials()).unwrap();
                let mut tools = Toolbelt::new();
                tools.backpack.insert(material, 8);
                workers.push(SimWorker::new(world, sim, machines, tools, MeteorSystem::quiet(), 0).unwrap());
                sessions.push(session); bridges.push(bridge);
            }
            let start = Instant::now();
            for (session, worker) in sessions.iter_mut().zip(&mut workers) {
                while !session.can_submit() {
                    session.service(worker).unwrap();
                    assert!(start.elapsed() < Duration::from_secs(5));
                    std::thread::sleep(Duration::from_micros(100));
                }
            }
            let pose = PeerPose { feet: focus, heading: Vec3::Z, pitch: 0.0, grounded: false };
            let mut neutral = request(focus, false);
            neutral.player_capsule.center = focus;
            let mut survivors = count;
            for tick in 1..=16u64 {
                let silent = count == 4 && tick == 5;
                if silent { survivors = 3; }
                for actor in 0..survivors {
                    let mut proposal = neutral.clone();
                    if tick == 1 { proposal.inventory_actions.push(InventoryAction::Analyze { material }); }
                    let worker = &mut workers[actor];
                    sessions[actor].submit(worker, &proposal, pose.clone(), Vec::new()).unwrap();
                    if worker.busy() { assert!(!finish(worker).confirmed); }
                }
                // Reverse peer arrival order, keep EOS per-peer order and inject
                // repeats before host processing. No different command order.
                for actor in (1..survivors).rev() {
                    while let Ok((peers, packet)) = bridges[actor].outgoing.try_recv() {
                        assert_eq!(peers, ["host".to_owned()]);
                        bridges[0].incoming.send((ids[actor].into(), packet.clone())).unwrap();
                        bridges[0].incoming.send((ids[actor].into(), packet)).unwrap();
                    }
                }
                if silent {
                    sessions[0].service(&mut workers[0]).unwrap();
                    assert_eq!(sessions[0].player_count(), 4, "a brief delay must not retire a peer");
                    assert!(!workers[0].busy());
                    sessions[0].wait_since = Instant::now() - HOST_ROUND_TIMEOUT - Duration::from_millis(1);
                }
                let start = Instant::now();
                while sessions[0].confirmed_tick.0 < tick {
                    sessions[0].service(&mut workers[0]).unwrap();
                    if workers[0].busy() { assert!(finish(&mut workers[0]).confirmed); }
                    assert!(start.elapsed() < Duration::from_secs(5), "host tick {tick}, {count} players");
                    std::thread::sleep(Duration::from_micros(100));
                }
                while let Ok((peers, packet)) = bridges[0].outgoing.try_recv() {
                    for actor in 1..survivors {
                        if peers.iter().any(|id| id == ids[actor]) {
                            bridges[actor].incoming.send(("host".into(), packet.clone())).unwrap();
                            bridges[actor].incoming.send(("host".into(), packet.clone())).unwrap();
                        }
                    }
                }
                for actor in 1..survivors {
                    let start = Instant::now();
                    while sessions[actor].confirmed_tick.0 < tick {
                        sessions[actor].service(&mut workers[actor]).unwrap();
                        if workers[actor].busy() { assert!(finish(&mut workers[actor]).confirmed); }
                        assert!(start.elapsed() < Duration::from_secs(5), "guest {actor}, tick {tick}");
                        std::thread::sleep(Duration::from_micros(100));
                    }
                }
                assert_eq!(sessions[0].player_count(), survivors);
                if silent {
                    bridges[0].update_presence(&ids.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>());
                    sessions[0].receive("c".into(), vec![1, 2, 3]).unwrap();
                    assert!(!sessions[0].actor_active(3), "an old identity cannot silently enter the old game");
                }
                let hash = workers[0].request_state_hashes().unwrap().recv().unwrap();
                for worker in &mut workers[1..survivors] {
                    assert_eq!(worker.request_state_hashes().unwrap().recv().unwrap(), hash, "tick {tick}, {count} players");
                }
            }
        }
    }

    #[test]
    fn first_round_has_longer_startup_grace_then_retires_only_missing_actor() {
        let manifest = Manifest::from_bytes(71,b"world",[0;32]).unwrap();
        let ids = ["host", "a", "b", "c"];
        let (mut host, _bridge) = GameSession::new(manifest, &fault_snapshot(&ids,"host","host")).unwrap();
        for actor in [0,1,2] { host.barrier.submit(TickId(1),actor,Input {previous_hash:0,commands:vec![vec![actor as u8]]}).unwrap(); }
        host.wait_since = Instant::now() - HOST_ROUND_TIMEOUT - Duration::from_millis(1);
        assert!(host.host_batch(10).unwrap().is_none());
        assert_eq!(host.player_count(),4);
        host.wait_since = Instant::now() - HOST_FIRST_ROUND_TIMEOUT - Duration::from_millis(1);
        assert_eq!(host.host_batch(10).unwrap().unwrap().len(),3);
        assert_eq!(host.player_count(),3);
    }

    fn input_fixture() -> GameInput {
        let focus = Vec3::new(1_234.125, -985.25, 99.0625);
        let mut request = crate::replay_tests::command(3, focus, None);
        request.eye.x = f32::from_bits(0x447f_1234);
        request.look.z = -0.0;
        request.controls.rail_mode = vi_machines::rail_geometry::RailMode::Corner;
        request.controls.pose.heading = Some(glam::Quat::from_rotation_x(0.7));
        request.input.primary_pressed = true;
        request.target = Some(vi_world::RayHit {
            cell: glam::IVec3::new(-16, 5, 333), normal: glam::IVec3::Y,
            distance: 3.125, point: focus, material: 2,
        });
        request.inventory_actions.push(crate::tools::InventoryAction::Analyze { material: 2 });
        request.reward_toggles.push((9, 1));
        request.reward_pickups.push(0x0102_FEDC_9876_5432);
        GameInput {
            confirmed_tick: 10,
            observations: Vec::new(),
            rail_mode: request.controls.rail_mode,
            command: TickCommand::from_request(&request),
            pose: PeerPose { feet: focus, heading: Vec3::Z, pitch: -0.0, grounded: true },
        }
    }

    #[test]
    fn multiplayer_grant_all_survives_command_encoding() {
        use crate::tools::InventoryAction;
        let mut input = input_fixture();
        input.command.inventory_actions = vec![
            InventoryAction::GrantAll { target: None },
            InventoryAction::GrantAll { target: Some(2) },
        ];
        let (_, request) = GameSession::checked_input(&input.encode().unwrap()).unwrap();
        assert!(matches!(request.inventory_actions.as_slice(), [
            InventoryAction::GrantAll { target: None },
            InventoryAction::GrantAll { target: Some(2) },
        ]));
    }

    #[test]
    fn drill_vacuum_roundtrips_with_the_regular_compact_command() {
        let mut input = input_fixture();
        let original_len = input.encode().unwrap().len();
        input.command.controls.tool = crate::tools::Tool::DrillVacuum;
        let encoded = input.encode().unwrap();
        let (_, request) = GameSession::checked_input(&encoded).unwrap();
        assert_eq!(request.controls.tool, crate::tools::Tool::DrillVacuum);
        assert_eq!(original_len, encoded.len());
    }

    #[test]
    fn binary_command_roundtrip_preserves_every_serialized_bit_and_is_smaller_than_json() {
        use bincode::Options;
        let input = input_fixture();
        // Old JSON included the protocol version on every command.
        let mut old = serde_json::to_value(&input).unwrap();
        old["version"] = serde_json::Value::String(GAME_WIRE_VERSION.replace("wire11", "wire10"));
        let json = serde_json::to_vec(&old).unwrap();
        let encoded = input.encode().unwrap();
        let decoded = GameInput::decode(&encoded).unwrap();
        assert_eq!(command_codec().serialize(&decoded).unwrap(), command_codec().serialize(&input).unwrap());
        assert_eq!(decoded.encode().unwrap(), encoded);
        let (pose, request) = GameSession::checked_input(&encoded).unwrap();
        assert_eq!(request.eye.x.to_bits(), 0x447f_1234);
        assert_eq!(request.look.z.to_bits(), (-0.0f32).to_bits());
        assert_eq!(pose.pitch.to_bits(), (-0.0f32).to_bits());
        assert_eq!(request.controls.rail_mode, vi_machines::rail_geometry::RailMode::Corner);
        assert_eq!(request.controls.pose.heading, input.command.controls.pose.heading);
        assert_eq!(request.reward_pickups, input.command.reward_pickups);
        assert_eq!(request.reward_toggles, input.command.reward_toggles);
        assert!(request.network_observations.is_some());
        assert!(encoded.len() < json.len() / 2);
        assert!(encoded.len() <= GAME_CHUNK);
        let batch = |payload: Vec<u8>| (0..4).map(|actor| (actor, Input { previous_hash: 9, commands: vec![payload.clone()] })).collect();
        let old_grant = encode_round(0b1111, &batch(json.clone())).unwrap();
        let new_grant = encode_round(0b1111, &batch(encoded.clone())).unwrap();
        assert!(new_grant.len() < old_grant.len() / 2);
        println!("wire6 input: {} -> {} bytes, {} -> {} reliable packets; four-player grant: {} -> {} bytes, {} -> {} reliable packets",
            json.len(), encoded.len(), json.len().div_ceil(GAME_CHUNK), encoded.len().div_ceil(GAME_CHUNK),
            old_grant.len(), new_grant.len(), old_grant.len().div_ceil(GRANT_CHUNK), new_grant.len().div_ceil(GRANT_CHUNK));
    }

    #[test]
    fn binary_command_rejects_malformed_oversized_trailing_and_nonfinite_data() {
        use bincode::Options;
        let input = input_fixture();
        let mut raw = vec![COMMAND_RAW];
        raw.extend(command_codec().serialize(&input).unwrap());
        assert!(GameInput::decode(&raw).is_ok());
        assert!(GameInput::decode(&[]).is_err());
        assert!(GameInput::decode(&[99, 1]).is_err());
        assert!(GameInput::decode(&raw[..raw.len() - 1]).is_err());
        let mut trailing = raw;
        trailing.push(1);
        assert!(GameInput::decode(&trailing).is_err());
        assert!(GameInput::decode(&vec![0; MAX_INPUT + 1]).is_err());
        let mut bomb = vec![COMMAND_ZSTD];
        bomb.extend(zstd::bulk::compress(&vec![0; MAX_COMMAND_BYTES + 1], 1).unwrap());
        assert!(GameInput::decode(&bomb).is_err());
        assert!(GameInput::decode(&serde_json::to_vec(&input_fixture()).unwrap()).is_err());
        let mut too_many = input_fixture();
        too_many.command.reward_pickups = vec![1; MAX_INPUT_ITEMS + 1];
        assert!(too_many.encode().is_err());
        let mut raw = vec![COMMAND_RAW];
        raw.extend(command_codec().serialize(&too_many).unwrap());
        assert!(GameInput::decode(&raw).is_err());
        let mut bad_float = input_fixture();
        bad_float.command.eye.x = f32::NAN;
        assert!(GameSession::checked_input(&bad_float.encode().unwrap()).is_err());
        let mut bad_heading = input_fixture();
        bad_heading.command.controls.pose.heading = Some(glam::Quat::from_xyzw(0., 0., 0., 0.));
        assert!(GameSession::checked_input(&bad_heading.encode().unwrap()).is_err());
        bad_heading.command.controls.pose.heading = Some(glam::Quat::from_xyzw(f32::NAN, 0., 0., 1.));
        assert!(GameSession::checked_input(&bad_heading.encode().unwrap()).is_err());
        let mut repeated = input_fixture();
        repeated.command.reward_pickups = vec![1; MAX_INPUT_ITEMS];
        repeated.command.inventory_actions = vec![crate::tools::InventoryAction::Analyze {material: 2}; MAX_INPUT_ITEMS];
        let encoded = repeated.encode().unwrap();
        assert_eq!(encoded[0], COMMAND_ZSTD);
        assert_eq!(GameInput::decode(&encoded).unwrap().command.reward_pickups.len(), MAX_INPUT_ITEMS);
        assert!(GameInput::decode(&encoded[..encoded.len() - 1]).is_err());
    }

    #[test]
    fn fragmented_binary_proposal_and_grant_keep_exact_payload_and_bounds() {
        let manifest = Manifest::from_bytes(88, b"world", [0; 32]).unwrap();
        let snapshot = |local: &str| crate::eos::LobbySnapshot {
            local_id: local.into(), owner_id: "host".into(),
            members: vec!["host".into(), "guest".into()],
            member_names: vec!["Host".into(), "Guest".into()],
            member_shaders: [2; 4], save_name: None, save_revision: None,
            ready_ids: Vec::new(), running: true,
        };
        let (mut host, bridge) = GameSession::new(manifest, &snapshot("host")).unwrap();
        let (mut guest, _) = GameSession::new(manifest, &snapshot("guest")).unwrap();
        let mut input = input_fixture();
        input.confirmed_tick = 0;
        input.command.reward_pickups = (0..MAX_INPUT_ITEMS as u64)
            .map(|n| vi_core::determinism::mix64(n)).collect();
        let bytes = input.encode().unwrap();
        assert!(bytes.len() > GAME_CHUNK);
        host.confirmed_hashes.insert(TickId::ZERO, 123);
        let make_packet = |index: usize, chunk: &[u8]| {
            let mut packet = GAME_PREFIX.to_vec();
            packet.extend_from_slice(&manifest.id.to_le_bytes());
            packet.extend_from_slice(&NETWORK_SIMULATION_RULES_VERSION.to_le_bytes());
            packet.extend_from_slice(&1u64.to_le_bytes());
            packet.extend_from_slice(&123u64.to_le_bytes());
            packet.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            packet.extend_from_slice(&((index * GAME_CHUNK) as u32).to_le_bytes());
            packet.extend_from_slice(chunk);
            packet
        };
        let packets: Vec<_> = bytes.chunks(GAME_CHUNK).enumerate()
            .map(|(index, chunk)| make_packet(index, chunk)).collect();
        assert!(packets.len() >= 2 && packets.iter().all(|p| p.len() <= MAX_PACKET));
        let (mut malformed, _) = GameSession::new(manifest, &snapshot("host")).unwrap();
        assert!(malformed.receive_input(1, &packets[1]).is_err()); // missing first fragment
        for packet in &packets {
            host.receive_input(1, packet).unwrap();
            host.receive_input(1, packet).unwrap();
        }
        // Retry the entire assembled proposal again, including its nonzero offsets.
        for packet in &packets { host.receive_input(1, packet).unwrap(); }
        assert!(host.partial.is_empty());
        host.barrier.submit(TickId(1), 0, Input { previous_hash: 0, commands: vec![bytes.clone()] }).unwrap();
        let expected = host.host_batch(123).unwrap().unwrap();
        let mut fragments = 0;
        while let Ok((recipients, packet)) = bridge.outgoing.try_recv() {
            assert_eq!(recipients, vec!["guest".to_owned()]);
            assert!(packet.len() <= MAX_PACKET);
            guest.receive_grant(&packet).unwrap();
            guest.receive_grant(&packet).unwrap();
            fragments += 1;
        }
        assert!(fragments >= 2);
        assert_eq!(guest.guest_batch(123).unwrap().unwrap(), expected);
        assert_eq!(expected[&1].commands, vec![bytes]);
        assert!(guest.grants.is_empty());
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
    fn lobby_chat_scope_identity_and_rate_are_independent_of_world() {
        let snapshot = crate::eos::LobbySnapshot {
            running: false, local_id: "a".into(), owner_id: "a".into(),
            members: vec!["a".into(), "b".into()], member_names: vec!["Local".into(), "Remote\nPlayer".into()],
            member_shaders: [2; 4], save_name: None, save_revision: None, ready_ids: vec![],
        };
        let now = Instant::now();
        let mut chat = LobbyChat::default();
        chat.observe("immutable-lobby-1", &snapshot.members);
        let scope = lobby_chat_scope("immutable-lobby-1");
        let (packet, name) = chat.prepare(&snapshot, "  Привет!  ", now).unwrap();
        assert_eq!(name, "Local");
        assert_eq!(decode_text(LOBBY_CHAT_PREFIX, scope, &packet), Some("Привет!"));
        assert!(decode_chat(scope, &packet).is_none());
        assert!(chat.receive(&snapshot, "unknown", &packet, now).is_none());
        assert_ne!(chat_nickname("Система", 1), "Система");
        assert_eq!(chat_nickname("Foo: bar", 1), "Foo bar");
        assert!(chat.receive(&snapshot, "a", &packet, now).is_none());
        assert_eq!(chat.receive(&snapshot, "b", &packet, now), Some(("RemotePlayer".into(), "Привет!".into())));
        assert!(chat.receive(&snapshot, "b", &encode_chat(scope, "world").unwrap(), now).is_none());
        let forged = encode_text(LOBBY_CHAT_PREFIX, scope, "/gamerule doDaylightCycle false").unwrap();
        for _ in 1..CHAT_RATE_BURST as usize {
            assert!(chat.receive(&snapshot, "b", &forged, now).is_some());
        }
        assert!(chat.receive(&snapshot, "b", &forged, now).is_none());
        assert!(chat.prepare(&snapshot, &"🚀".repeat(MAX_CHAT_CHARS + 1), now).is_err());
        assert!(chat.prepare(&snapshot, "a\nb", now).is_err());
        chat.observe("immutable-lobby-2", &snapshot.members);
        assert!(chat.receive(&snapshot, "b", &packet, now).is_none());
        let new_scope = lobby_chat_scope("immutable-lobby-2");
        assert!(chat.receive(&snapshot, "b", &encode_text(LOBBY_CHAT_PREFIX, new_scope, "new lobby").unwrap(), now).is_some());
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
use crate::sim_worker::{SimWorker, StateHashes, TickRequest, NetworkRoundCompletion, NETWORK_HASH_INTERVAL};
use crate::peer_pose::{self, PoseTrack, VisualPose};
use crate::voice::{self, Frame as VoiceFrame};
use crate::network_profile::{NetworkProfile, PeerProbe, probe_packet, decode_probe};
#[cfg(any(debug_assertions, test))]
use crate::recording::format::TickCommand;
#[cfg(not(any(debug_assertions, test)))]
use crate::network_tick::TickCommand;

const GAME_PREFIX: &[u8; 3] = b"VG9";
const GRANT_PREFIX: &[u8; 3] = b"VR9";
// Text is session-scoped, but never part of deterministic simulation input.
const CHAT_PREFIX: &[u8; 3] = b"VC1";
const LOBBY_CHAT_PREFIX: &[u8; 3] = b"VL1";
const CHAT_HEADER: usize = 3 + 8;
pub(crate) const MAX_CHAT_PENDING: usize = 64;
const CHAT_RATE_PER_SECOND: f32 = 4.0;
const CHAT_RATE_BURST: f32 = 16.0;
use crate::debug_console::{chat_character, valid_chat_text, MAX_CHAT_BYTES};
#[cfg(test)]
use crate::debug_console::MAX_CHAT_CHARS;

fn encode_text(prefix: &[u8; 3], scope: u64, text: &str) -> Option<Vec<u8>> {
    let text = text.trim();
    if !valid_chat_text(text) { return None; }
    let mut packet = prefix.to_vec();
    packet.extend_from_slice(&scope.to_le_bytes());
    packet.extend_from_slice(text.as_bytes());
    Some(packet)
}

fn decode_text<'a>(prefix: &[u8; 3], scope: u64, packet: &'a [u8]) -> Option<&'a str> {
    if !packet.starts_with(prefix) || packet.len() <= CHAT_HEADER
        || packet.len() > CHAT_HEADER + MAX_CHAT_BYTES { return None; }
    if u64::from_le_bytes(packet[3..CHAT_HEADER].try_into().ok()?) != scope { return None; }
    let text = std::str::from_utf8(&packet[CHAT_HEADER..]).ok()?;
    valid_chat_text(text).then_some(text)
}

fn encode_chat(manifest_id: u64, text: &str) -> Option<Vec<u8>> {
    encode_text(CHAT_PREFIX, manifest_id, text)
}

fn decode_chat(manifest_id: u64, packet: &[u8]) -> Option<&str> {
    decode_text(CHAT_PREFIX, manifest_id, packet)
}

/// An EOS lobby ID is immutable while its short human code can be reused.
/// Lobby and game scopes have distinct prefixes, even when numeric IDs collide.
fn lobby_chat_scope(lobby_id: &str) -> u64 {
    let digest = Sha256::digest(lobby_id.as_bytes());
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}

fn chat_nickname(name: &str, index: usize) -> String {
    let cleaned: String = name.chars().filter(|ch| chat_character(*ch) && !matches!(ch, ':' | '[' | ']')).take(64).collect();
    let cleaned = cleaned.trim();
    if cleaned.is_empty() || cleaned.eq_ignore_ascii_case("System") || matches!(cleaned, "Система" | "Вы") {
        format!("Игрок {}", index + 1)
    } else { cleaned.to_owned() }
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

/// Bounded per-lobby rate state. Names are looked up from the authenticated
/// snapshot; the incoming packet contains only a scope and message bytes.
#[derive(Default)]
pub(crate) struct LobbyChat {
    lobby_id: String,
    rates: BTreeMap<String, ChatRate>,
}

impl LobbyChat {
    pub fn observe(&mut self, lobby_id: &str, members: &[String]) {
        if self.lobby_id != lobby_id {
            self.lobby_id = lobby_id.to_owned();
            self.rates.clear();
        }
        self.rates.retain(|id, _| members.contains(id));
    }

    pub fn prepare(&mut self, snapshot: &crate::eos::LobbySnapshot, text: &str, now: Instant)
        -> Result<(Vec<u8>, String)> {
        let packet = encode_text(LOBBY_CHAT_PREFIX, lobby_chat_scope(&self.lobby_id), text)
            .context("Сообщение должно содержать 1–256 видимых символов в одной строке")?;
        let index = snapshot.members.iter().position(|id| id == &snapshot.local_id)
            .context("Вы не в лобби")?;
        ensure!(self.rates.entry(snapshot.local_id.clone()).or_insert_with(|| ChatRate::new(now)).allow(now),
            "Слишком много сообщений; попробуйте чуть позже");
        Ok((packet, chat_nickname(snapshot.member_names.get(index).map_or("", String::as_str), index)))
    }

    pub fn receive(&mut self, snapshot: &crate::eos::LobbySnapshot, sender: &str, packet: &[u8], now: Instant)
        -> Option<(String, String)> {
        if sender == snapshot.local_id { return None; }
        let index = snapshot.members.iter().position(|id| id == sender)?;
        let text = decode_text(LOBBY_CHAT_PREFIX, lobby_chat_scope(&self.lobby_id), packet)?;
        if !self.rates.entry(sender.to_owned()).or_insert_with(|| ChatRate::new(now)).allow(now) { return None; }
        Some((chat_nickname(snapshot.member_names.get(index).map_or("", String::as_str), index), text.to_owned()))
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

pub(crate) const GAME_WIRE_VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "+wire11");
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
    // The VG9/VR9 packet prefixes and EOS bucket identify wire11;
    // no repeated version string is needed inside every input.
    /// Latest fully applied canonical checkpoint, independent of proposal sequence.
    confirmed_tick: u64,
    observations: Vec<crate::sim_worker::ObservedTarget>,
    rail_mode: vi_machines::rail_geometry::RailMode,
    command: TickCommand,
    pose: PeerPose,
}

// Compact, lossless command schema. Fixed little-endian float bits preserve the
// authoritative precision; bincode's varints shrink enum tags, counts and IDs.
// Try low-level Zstd only for larger inputs, and keep it only if it saves enough
// bytes to justify the extra work. Raw and decoded lengths are independently bounded.
const MAX_COMMAND_BYTES: usize = MAX_INPUT - 1;
const COMPRESS_MIN_BYTES: usize = 512;
const COMPRESS_MIN_SAVING: usize = 32;
const MAX_INPUT_ITEMS: usize = 256;
const COMMAND_RAW: u8 = 0;
const COMMAND_ZSTD: u8 = 1;

fn command_codec() -> impl bincode::Options {
    use bincode::Options;
    bincode::DefaultOptions::new()
        .with_little_endian()
        .with_varint_encoding()
        .with_limit(MAX_COMMAND_BYTES as u64)
        .reject_trailing_bytes()
}

impl GameInput {
    fn validate(&self) -> Result<()> {
        ensure!(self.observations.len() <= MAX_INPUT_ITEMS
            && self.command.inventory_actions.len() <= MAX_INPUT_ITEMS
            && self.command.reward_toggles.len() <= MAX_INPUT_ITEMS
            && self.command.reward_pickups.len() <= MAX_INPUT_ITEMS, "Too many game input items");
        #[cfg(any(debug_assertions, test))]
        ensure!(!self.command.inventory_actions.iter().any(|action| matches!(action, crate::tools::InventoryAction::Debug(_))),
            "Debug command is not valid multiplayer input");
        Ok(())
    }

    fn encode(&self) -> Result<Vec<u8>> {
        use bincode::Options;
        self.validate()?;
        let raw = command_codec().serialize(self).context("Encode game input")?;
        if raw.len() >= COMPRESS_MIN_BYTES {
            let compressed = zstd::bulk::compress(&raw, 1).context("Compress game input")?;
            if compressed.len().saturating_add(COMPRESS_MIN_SAVING) <= raw.len() {
                let mut packet = Vec::with_capacity(compressed.len() + 1);
                packet.push(COMMAND_ZSTD);
                packet.extend_from_slice(&compressed);
                return Ok(packet);
            }
        }
        let mut packet = Vec::with_capacity(raw.len() + 1);
        packet.push(COMMAND_RAW);
        packet.extend_from_slice(&raw);
        Ok(packet)
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        use bincode::Options;
        ensure!((2..=MAX_INPUT).contains(&bytes.len()), "Invalid game input length");
        let decoded;
        let raw = match bytes[0] {
            COMMAND_RAW => &bytes[1..],
            COMMAND_ZSTD => {
                let mut decoder = zstd::bulk::Decompressor::new()?;
                decoder.set_parameter(zstd::zstd_safe::DParameter::WindowLogMax(16))?;
                decoded = decoder.decompress(&bytes[1..], MAX_COMMAND_BYTES)
                    .context("Invalid compressed game input")?;
                decoded.as_slice()
            }
            _ => return Err(anyhow!("Unknown game input codec")),
        };
        ensure!((1..=MAX_COMMAND_BYTES).contains(&raw.len()), "Invalid decoded game input length");
        let input: Self = command_codec().deserialize(raw).context("Invalid binary game input")?;
        input.validate()?;
        Ok(input)
    }
}

// Latest-only, bounded cosmetic mailboxes. The game packet channel stays independent.
type PoseOutbox = Arc<Mutex<Option<Vec<u8>>>>;
type PoseInbox = Arc<Mutex<BTreeMap<String, (u64, VisualPose)>>>;
type GameplayWire = (Vec<String>, Vec<u8>);

// Four peers, eight outstanding ticks, and bounded grants: cap pending bytes
// independently per peer including packet framing. Normal delivery allocates
// no retry copies. Only a rejected SDK send is queued.
const MAX_RETRY_BYTES: usize = 4 * 1024 * 1024;
const RELIABLE_RETRY_INTERVAL: Duration = Duration::from_millis(50);
#[derive(Default)]
struct RetryPeer { packets: VecDeque<Vec<u8>>, bytes: usize, blocked_until: Option<Instant> }
#[derive(Default)]
struct ReliableRetry { peers: BTreeMap<String, RetryPeer> }
impl ReliableRetry {
    fn enqueue(&mut self, peer: &str, packet: &[u8], now: Instant,
        send: &mut impl FnMut(&str, &[u8]) -> bool) -> Result<()> {
        if !self.peers.contains_key(peer) && send(peer, packet) { return Ok(()); }
        let pending = self.peers.entry(peer.to_owned()).or_default();
        if pending.packets.is_empty() { pending.blocked_until = Some(now + RELIABLE_RETRY_INTERVAL); }
        ensure!(pending.bytes.saturating_add(packet.len()) <= MAX_RETRY_BYTES, "Reliable retry queue exceeded bound");
        pending.bytes += packet.len();
        pending.packets.push_back(packet.to_vec());
        Ok(())
    }

    fn flush(&mut self, reachable: impl Fn(&str) -> bool, mut budget: usize, now: Instant,
        send: &mut impl FnMut(&str, &[u8]) -> bool) {
        self.peers.retain(|peer, pending| {
            if !reachable(peer) { return false; }
            if pending.blocked_until.is_some_and(|until| now < until) { return true; }
            pending.blocked_until = None;
            for _ in 0..32 {
                if budget == 0 { break; }
                let Some(packet) = pending.packets.front() else { break; };
                budget -= 1;
                if !send(peer, packet) { pending.blocked_until = Some(now + RELIABLE_RETRY_INTERVAL); break; }
                pending.bytes -= packet.len();
                pending.packets.pop_front();
            }
            !pending.packets.is_empty()
        });
    }
}

type Membership = Arc<Mutex<u8>>;

const VOICE_QUEUE: usize = 24;
type VoiceInbox = (u32, VoiceFrame, Instant);

/// Application-level reliable gameplay payloads accepted by EOS, excluding
/// voice, cosmetic poses, chat and transport retransmission/overhead.
struct GameplayTraffic {
    since: Instant,
    sent_bytes: usize,
    sent_packets: usize,
    received_bytes: usize,
    received_packets: usize,
    failed_sends: usize,
    send_limit_hits: usize,
    receive_limit_hits: usize,
}
impl GameplayTraffic {
    fn new() -> Self {
        Self { since: Instant::now(), sent_bytes: 0, sent_packets: 0, received_bytes: 0, received_packets: 0, failed_sends: 0, send_limit_hits: 0, receive_limit_hits: 0 }
    }
    fn report_if_due(&mut self, profile: &NetworkProfile, retry_packets: usize, retry_bytes: usize) -> bool {
        let seconds = self.since.elapsed().as_secs_f64();
        if seconds < 2.0 { return false; }
        if self.sent_packets + self.received_packets > 0 {
            log::info!("gameplay payload: send {:.1} KiB/s, {:.1} packets/s; receive {:.1} KiB/s, {:.1} packets/s",
                self.sent_bytes as f64 / (1024.0 * seconds), self.sent_packets as f64 / seconds,
                self.received_bytes as f64 / (1024.0 * seconds), self.received_packets as f64 / seconds);
        }
        let (incoming, incoming_peak) = profile.incoming.sample();
        let (outgoing, outgoing_peak) = profile.outgoing.sample();
        profile.record(format_args!("traffic seconds={seconds:.3} sent_bytes={} sent_packets={} received_bytes={} received_packets={} failed_sends={} send_limit_hits={} receive_limit_hits={} incoming_queue={incoming} incoming_peak={incoming_peak} outgoing_queue={outgoing} outgoing_peak={outgoing_peak} retry_packets={retry_packets} retry_bytes={retry_bytes}", self.sent_bytes,self.sent_packets,self.received_bytes,self.received_packets,self.failed_sends,self.send_limit_hits,self.receive_limit_hits));
        *self = Self::new();
        true
    }
}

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
    gameplay_traffic: Mutex<GameplayTraffic>,
    reliable_retry: Mutex<ReliableRetry>,
    profile: Arc<NetworkProfile>,
    probes: Mutex<([PeerProbe;4], Instant, u64)>,
}
impl SessionBridge {
    pub(crate) fn is_host(&self) -> bool { self.roster.first() == Some(&self.local_id) }

    // The EOS roster describes transport reachability, not simulation
    // membership. A returning player does not re-enter an old lockstep.
    pub fn update_presence(&self, members: &[String]) {
        let mask = self.roster.iter().enumerate().fold(0u8, |mask, (i, id)| {
            if members.contains(id) { mask | (1 << i) } else { mask }
        });
        let mut present = self.present.lock().unwrap_or_else(|e| e.into_inner());
        if *present != mask { self.profile.record(format_args!("presence old_mask={} new_mask={mask}", *present)); }
        *present = mask;
    }

    pub(crate) fn record_end_reason(&self, requested_leave: bool, resume: bool) {
        self.profile.record(format_args!("transport_end_reason requested_leave={requested_leave} resume_lobby={resume} reconnect_attempt={}",!requested_leave && !resume));
    }

    pub fn pump(&self, client: &mut crate::eos::LobbyClient) -> Result<()> {
        let mut traffic = self.gameplay_traffic.lock().unwrap_or_else(|e| e.into_inner());
        let mut retry = self.reliable_retry.lock().unwrap_or_else(|e| e.into_inner());
        let host = self.roster.first() == Some(&self.local_id);
        let active = *self.active.lock().unwrap_or_else(|e| e.into_inner());
        let present = *self.present.lock().unwrap_or_else(|e| e.into_inner());
        let reachable = |peer: &str| self.roster.iter().position(|id| id == peer)
            .is_some_and(|i| (active & present) & (1 << i) != 0);
        // Retry only before new packets, in exactly the original order per recipient.
        // A failed send to one member must never block the other members.
        let mut send = |peer: &str, packet: &[u8]| match client.send(peer, packet) {
            Ok(()) => { traffic.sent_bytes += packet.len(); traffic.sent_packets += 1; true }
            Err(error) => { traffic.failed_sends += 1; log::debug!("Gameplay send deferred to {peer}: {error:#}"); false }
        };
        let retry_now = Instant::now();
        retry.flush(reachable, 96, retry_now, &mut send);
        let mut queue_limit = false;
        for i in 0..96 {
            match self.outgoing.try_recv() {
                Ok((peers, packet)) => {
                    self.profile.outgoing.pop();
                    if i == 95 { queue_limit = true; }
                    for peer in peers {
                        if peer == self.local_id { continue; }
                        if let Err(error) = retry.enqueue(&peer, &packet, retry_now, &mut send) {
                            if !host { return Err(error); }
                            // Normal eight-tick prediction limits keep this far below
                            // the bound. A wedged member cannot exhaust host memory.
                            log::warn!("Retiring peer {peer}: {error:#}");
                            retry.peers.remove(&peer);
                            if let Some(actor) = self.roster.iter().position(|id| id == &peer) {
                                *self.present.lock().unwrap_or_else(|e| e.into_inner()) &= !(1 << actor);
                            }
                        }
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(anyhow!("Game session ended")),
            }
        }
        drop(send);
        if queue_limit { traffic.send_limit_hits += 1; }
        let retry_packets = retry.peers.values().map(|peer| peer.packets.len()).sum();
        let retry_bytes = retry.peers.values().map(|peer| peer.bytes).sum();
        drop(retry);
        anyhow::ensure!(!client.needs_reset(), "EOS platform expired");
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
                        if let Err(error) = client.send_chat(peer, &packet) {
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
        for i in 0..96 {
            let (sender, packet) = match client.receive() {
                Ok(Some(packet)) => packet,
                Ok(None) => break,
                Err(error) if !client.needs_reset() => {
                    log::debug!("Transient gameplay receive failure: {error:#}"); break;
                }
                Err(error) => return Err(error),
            };
            if i == 95 { traffic.receive_limit_hits += 1; }
            if !reachable(&sender) || sender == self.local_id { continue; }
            if packet.starts_with(GAME_PREFIX) || packet.starts_with(GRANT_PREFIX) {
                traffic.received_bytes += packet.len();
                traffic.received_packets += 1;
                self.profile.incoming.push();
                if self.incoming.send((sender, packet)).is_err() { self.profile.incoming.pop(); return Err(anyhow!("Game session ended")); }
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
        // A separate reliable text channel cannot consume the gameplay receive
        // budget. Invalid or flooded chat never stops the world.
        for _ in 0..16 {
            let (sender, packet) = match client.receive_chat() {
                Ok(Some(frame)) => frame,
                Ok(None) => break,
                Err(error) => { log::debug!("Game chat receive failed: {error:#}"); break; }
            };
            if sender != self.local_id && reachable(&sender)
                && decode_chat(self.pose_manifest, &packet).is_some() {
                let _ = self.chat_incoming.try_send((sender, packet));
            }
        }
        let report = traffic.report_if_due(&self.profile, retry_packets, retry_bytes);
        drop(traffic);
        let mut probe_state = self.probes.lock().unwrap_or_else(|e| e.into_inner());
        let (probes, next_probe, sequence) = &mut *probe_state;
        let now = Instant::now();
        if now >= *next_probe {
            *next_probe = now + Duration::from_secs(1);
            *sequence = sequence.wrapping_add(1);
            let packet = probe_packet(self.pose_manifest, *sequence, false);
            for (actor,peer) in self.roster.iter().enumerate().filter(|(_,peer)| *peer != &self.local_id && reachable(peer)) {
                if client.send_visual(peer, &packet).is_ok() { probes[actor].sent(*sequence,now); }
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
            if let Some((sequence,reply)) = decode_probe(self.pose_manifest,&packet) {
                if reply {
                    if let Some(actor)=self.roster.iter().position(|peer| *peer==sender) { probes[actor].reply(sequence,Instant::now()); }
                } else {
                    let _ = client.send_visual(&sender,&probe_packet(self.pose_manifest,sequence,true));
                }
                continue;
            }
            let Some((sequence,pose)) = peer_pose::decode(self.pose_manifest,&packet) else { continue };
            let mut inbox = self.pose_incoming.lock().unwrap_or_else(|e| e.into_inner());
            if inbox.get(&sender).is_none_or(|(old,_)| sequence > *old) {
                inbox.insert(sender,(sequence,pose));
            }
        }
        if report { for (actor,probe) in probes.iter_mut().enumerate().take(self.roster.len()) {
            if self.roster[actor] != self.local_id { probe.report(&self.profile,actor); }
        } }
        drop(probe_state);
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
    next_local_proposal: TickId,
    initial_hash_reply: Option<Receiver<StateHashes>>,
    round_replies: VecDeque<Receiver<NetworkRoundCompletion>>,
    checkpoint_tick: TickId,
    deferred_hashes: BTreeMap<(TickId,u32),u64>,
    hash: Option<u64>,
    confirmed_tick: TickId,
    confirmed_hashes: BTreeMap<TickId, u64>,
    wait_since: Instant,
    report_since: Instant,
    report_rounds: u32,
    report_ticks: u32,
    report_wait_ms: f64,
    profile: Arc<NetworkProfile>,
    last_service: Instant,
    stall_kind: usize,
    stall_ms: [f64;5],
    stall_report_since: Instant,
}
impl GameSession {
    pub fn new(manifest: Manifest, snapshot: &crate::eos::LobbySnapshot) -> Result<(Self, SessionBridge)> {
        let mut roster = snapshot.members.clone();
        roster.sort_unstable();
        ensure!((1..=4).contains(&roster.len()) && roster.windows(2).all(|pair| pair[0] != pair[1]),
            "Invalid multiplayer roster: expected one to four unique members");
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
        let profile = NetworkProfile::new(manifest.id, local_actor, roster.len());
        profile.record(format_args!("build {} simulation_rules={}", crate::diagnostics::build_id(), NETWORK_SIMULATION_RULES_VERSION));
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
            gameplay_traffic: Mutex::new(GameplayTraffic::new()),
            reliable_retry: Mutex::new(ReliableRetry::default()),
            profile: profile.clone(), probes: Mutex::new((std::array::from_fn(|_| PeerProbe::default()), Instant::now(), 0)),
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
            next_local_proposal:TickId(1), initial_hash_reply:None, round_replies:VecDeque::new(), checkpoint_tick:TickId::ZERO, deferred_hashes:BTreeMap::new(), hash: None, confirmed_tick: TickId::ZERO, confirmed_hashes: BTreeMap::new(), wait_since: Instant::now(),
            report_since: Instant::now(), report_rounds: 0, report_ticks: 0, report_wait_ms: 0.0,
            profile, last_service: Instant::now(), stall_kind: 0, stall_ms: [0.0;5], stall_report_since: Instant::now(),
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
    pub(crate) fn set_closing(&mut self, closing: bool) { if self.closing != closing { self.profile.record(format_args!("closing value={closing}")); } self.closing = closing; }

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
        self.profile.record(format_args!("retired actor={actor} active_mask={}", self.active_mask));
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
    pub(crate) fn render_actor_pose(&self, actor: u32, now: Instant) -> Option<VisualPose> {
        self.visual_poses.get(&actor)?.sample(now).map(|state| state.pose)
    }

    pub fn render_peers(&self, now: Instant) -> Vec<(u32, String, VisualPose)> {
        let mut peers = Vec::new();
        for (index,name) in self.names.iter().enumerate() {
            let actor = index as u32;
            if actor == self.local_actor || !self.actor_active(actor) { continue; }
            if let Some(state) = self.visual_poses.get(&actor).and_then(|track| track.sample(now)) {
                peers.push((actor,name.clone(),state.pose));
            } else if let Some(state) = self.poses.get(&actor) {
                // Initial pose until the independent visual stream first arrives.
                peers.push((actor,name.clone(),VisualPose {
                    feet: state.feet, heading: state.heading, velocity: Vec3::ZERO,
                    pitch: state.pitch, grounded: state.grounded, arrival_s: None, body_up: None, body: None, held: None,
                }));
            }
        }
        #[cfg(any(debug_assertions, test))]
        if let Some(sample) = self.puppet.as_ref().and_then(|p| p.sample(now)) {
            peers.push((u32::MAX,format!("Манекен · RTT 90 мс · прогноз {} мс",sample.predicted_ms),sample.pose));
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
        Self::checked_command(GameInput::decode(bytes)?)
    }

    fn checked_command(input: GameInput) -> Result<(PeerPose, TickRequest)> {
        ensure!(input.pose.valid(), "Invalid player pose");
        ensure!(input.command.network_geometry_valid(), "Invalid player capsule or pressure");
        let mut request = input.command.to_request();
        request.network_observations = Some(input.observations);
        // Keep the recording schema independent of the explicit network rail mode.
        request.controls.rail_mode = input.rail_mode;
        ensure!(request.eye.is_finite() && request.focus.is_finite() && request.look.is_finite(), "Invalid player input");
        // Binary float fields support non-finite bit patterns that JSON did not.
        let controls = &input.command.controls;
        let pressure = request.foot_pressure;
        ensure!(request.player_mass_kg.is_finite()
            && controls.adjust.is_finite()
            && controls.pose.height_m.is_finite()
            && controls.pose.heading.is_none_or(crate::build_pose::valid_heading)
            && controls.pose.held.is_none_or(|held| held.origin.is_finite() && held.rotation.is_finite())
            && request.target.is_none_or(|hit| hit.point.is_finite() && hit.distance.is_finite())
            && request.input.anchor.is_none_or(|basis| basis.origin.is_finite()
                && basis.right.is_finite() && basis.up.is_finite() && basis.forward.is_finite())
            && request.input.player_capsule.is_none_or(|capsule| capsule.center.is_finite()
                && capsule.axis.is_finite() && capsule.radius.is_finite() && capsule.half_segment.is_finite())
            && pressure.mass_kg.is_finite() && pressure.load_factor.is_finite() && pressure.impact_speed_m_s.is_finite(),
            "Invalid tool or player geometry");
        request.paused = false;
        request.budget = Some(vi_sim::SimBudget::default());
        ensure!(request.world_rules.is_none_or(|rules| rules.valid()), "Invalid world rules");
        request.ship_fraction = None;
        request.send_rocket = false;
        request.grant_progression = false;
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
        // A complete proposal can already be waiting in the barrier. A retry of
        // any fragment must compare with that immutable command, not reopen it.
        if let Some(input) = self.barrier.inputs_at(TickId(round)).and_then(|batch| batch.get(&actor)) {
            let command = &input.commands[0];
            ensure!(command.len() == size && command[offset..offset + data.len() - INPUT_HEADER] == data[INPUT_HEADER..],
                "Conflicting repeated game input");
            let wire = GameInput::decode(command)?;
            let checkpoint = TickId(wire.confirmed_tick);
            if self.confirmed_hashes.contains_key(&checkpoint) {
                self.check_reported_hash(actor, TickId(round), checkpoint, hash)?;
            } else if let Some(previous) = self.deferred_hashes.get(&(checkpoint, actor)) {
                ensure!(*previous == hash, "Conflicting repeated proposal checkpoint");
            }
            return Ok(());
        }
        let entry = self.partial.entry((round, actor)).or_insert_with(|| PendingPacket { hash, size, bytes: Vec::new() });
        ensure!(entry.hash == hash && entry.size == size, "Invalid game input metadata");
        append_ordered(&mut entry.bytes, size, offset, &data[INPUT_HEADER..]).map_err(anyhow::Error::msg)?;
        if entry.bytes.len() == size {
            let entry = self.partial.remove(&(round, actor)).unwrap();
            let wire = GameInput::decode(&entry.bytes)?;
            let checkpoint=TickId(wire.confirmed_tick);let sequence=TickId(round);
            ensure!(checkpoint<sequence && sequence.0-checkpoint.0<=MAX_PREDICTED_ROUNDS as u64+NETWORK_HASH_INTERVAL-1,"Invalid proposal checkpoint");
            if self.confirmed_hashes.contains_key(&checkpoint) {self.check_reported_hash(actor,sequence,checkpoint,entry.hash)?;}
            else if checkpoint>=self.checkpoint_tick {if let Some(old)=self.deferred_hashes.insert((checkpoint,actor),entry.hash){ensure!(old==entry.hash,"Peer changed checkpoint hash");}}
            Self::checked_command(wire)?;
            // This proposal can be several steps ahead of the checkpoint.
            // The hash was checked against its precise confirmed tick above.
            self.barrier.submit(TickId(round), actor, Input { previous_hash: 0, commands: vec![entry.bytes] })
                .map_err(|error| anyhow!("Network input rejected: {error:?}"))?;
        }
        Ok(())
    }

    fn check_reported_hash(&self, actor: u32, sequence: TickId, checkpoint: TickId, hash: u64) -> Result<()> {
        ensure!(checkpoint < sequence && sequence.0 - checkpoint.0 <= MAX_PREDICTED_ROUNDS as u64 + NETWORK_HASH_INTERVAL - 1,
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
        ensure!(grant.round == round && grant.hash == hash && grant.mask == mask && grant.size == size,
            "Invalid host grant metadata");
        append_ordered(&mut grant.bytes, size, offset, &data[GRANT_HEADER..]).map_err(anyhow::Error::msg)?;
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
                self.profile.outgoing.push();
                if self.outgoing.send((recipients.clone(), packet)).is_err() { self.profile.outgoing.pop(); return Err(anyhow!("EOS transport stopped")); }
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

    fn accept_checkpoint(&mut self,hashes:StateHashes) {
        self.hash=Some(hashes.total);self.checkpoint_tick=hashes.tick;self.confirmed_hashes.insert(hashes.tick,hashes.total);
        let reports:Vec<_>=self.deferred_hashes.range(..=(hashes.tick,u32::MAX)).map(|(&key,&hash)|(key,hash)).collect();
        for ((tick,actor),remote) in reports {
            self.deferred_hashes.remove(&(tick,actor));
            if self.confirmed_hashes.get(&tick).is_some_and(|&local|local!=remote) {log::warn!("Retiring actor {actor}: divergent checkpoint {}",tick.0);self.retire(actor);}
        }
        self.confirmed_hashes.retain(|tick,_|tick.0.saturating_add(120)>=hashes.tick.0);
    }
    fn collect_confirmed_hash(&mut self,worker:&mut SimWorker)->Result<bool> {
        if self.hash.is_none() {
            if self.initial_hash_reply.is_none(){self.initial_hash_reply=Some(worker.request_state_hashes()?);}
            let hashes=match self.initial_hash_reply.as_ref().unwrap().try_recv(){Ok(v)=>v,Err(TryRecvError::Empty)=>return Ok(false),Err(TryRecvError::Disconnected)=>return Err(anyhow!("Simulation hash worker stopped"))};
            self.confirmed_tick=hashes.tick;self.accept_checkpoint(hashes);self.initial_hash_reply=None;
        }
        while let Some(reply)=self.round_replies.front(){
            let completed=match reply.try_recv(){Ok(v)=>v,Err(TryRecvError::Empty)=>break,Err(TryRecvError::Disconnected)=>return Err(anyhow!("Simulation worker stopped"))};
            self.confirmed_tick=completed.tick;if let Some(hashes)=completed.checkpoint{self.accept_checkpoint(hashes);} self.round_replies.pop_front();
        }
        Ok(true)
    }

    pub fn service(&mut self, worker: &mut SimWorker) -> Result<()> {
        self.poll_transport(worker)?;self.service_ready(worker)
    }

    pub(crate) fn poll_transport(&mut self, worker: &mut SimWorker) -> Result<()> {
        let now = Instant::now();
        self.stall_ms[self.stall_kind] += now.saturating_duration_since(self.last_service).as_secs_f64()*1000.0;
        self.last_service = now;
        self.stall_kind = 0;
        if now.duration_since(self.stall_report_since) >= Duration::from_secs(2) {
            self.profile.record(format_args!("scheduler confirmed_tick={} pending_local={} pending_grants={} partial_packets={} idle_or_ready_ms={:.2} worker_busy_ms={:.2} hash_wait_ms={:.2} missing_inputs_ms={:.2} missing_grant_ms={:.2} missing_actor_count={}", self.confirmed_tick.0,self.local_pending.len(),self.grants.len(),self.partial.len(),self.stall_ms[0],self.stall_ms[1],self.stall_ms[2],self.stall_ms[3],self.stall_ms[4],if self.local_actor==0 {self.barrier.missing_actors().len()} else {0}));
            self.stall_ms=[0.0;5]; self.stall_report_since=now;
        }
        worker.set_network_profile(self.profile.clone());
        // Collect available checkpoint receipts without blocking local prediction.
        // Future peer reports are held until their checkpoint arrives.
        if self.closing { return Ok(()); }
        if self.hash.is_none() && self.initial_hash_reply.is_none() && worker.busy() {self.stall_kind=1;return Ok(());}
        if !self.collect_confirmed_hash(worker)? { self.stall_kind=2; return Ok(()); }
        for _ in 0..256 {
            match self.incoming.try_recv() {
                Ok((peer, bytes)) => { self.profile.incoming.pop(); self.receive(peer, bytes)?; },
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(anyhow!("Сетевая сессия завершена")),
            }
        }
        Ok(())
    }

    pub(crate) fn service_ready(&mut self,worker:&mut SimWorker)->Result<()> {
        if self.closing || self.hash.is_none(){return Ok(());}
        // Keep the established confirmed grant order while local prediction
        // is independent. Up to three canonical jobs per frame, gated only at
        // a periodic hash boundary, not on each individual worker reply.
        for _ in 0..3 {
            if self.local_pending.is_empty(){break;}
            if !worker.network_queue_available(){self.stall_kind=1;break;}
            let round=self.barrier.next_tick();
            let required=TickId((round.0-1)/NETWORK_HASH_INTERVAL*NETWORK_HASH_INTERVAL);
            if self.checkpoint_tick!=required{self.stall_kind=2;break;}
            let hash=self.hash.unwrap();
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
                    self.profile.record(format_args!("grants seconds={report_elapsed:.3} rounds={} grant_rate={:.2} elapsed_round_mean_ms={:.2} active={} pending_local={}",self.report_rounds, self.report_ticks as f64/report_elapsed,self.report_wait_ms/self.report_rounds as f64,self.player_count(),self.local_pending.len()));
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
                self.round_replies.push_back(worker.submit_peer_round(requests,predicted.then_some((sequence,self.local_actor)))?);
                self.wait_since = Instant::now();
            } else if self.local_actor != 0 {
                self.stall_kind=4;
                let timeout = if round == TickId(1) { SESSION_TIMEOUT } else { ROUND_TIMEOUT };
                ensure!(self.wait_since.elapsed() < timeout, "Хост не ответил: сетевая сессия остановлена");
                break;
            }
            else {self.stall_kind=3;break;}
        }
        Ok(())
    }

    pub fn can_submit(&self) -> bool {
        !self.closing && self.hash.is_some() && self.local_pending.len()<MAX_PREDICTED_ROUNDS
            && self.next_local_proposal.0<=self.confirmed_tick.0.saturating_add(MAX_PREDICTED_ROUNDS as u64)
    }

    pub fn submit(&mut self, worker: &mut SimWorker, request: &TickRequest, pose: PeerPose,
        observations: Vec<crate::sim_worker::ObservedTarget>) -> Result<()> {
        ensure!(self.can_submit(), "Prediction window is full");
        let round=self.next_local_proposal;
        let hash = self.hash.unwrap();
        let bytes = GameInput { confirmed_tick: self.checkpoint_tick.0, observations, rail_mode: request.controls.rail_mode,
            command: TickCommand::from_request(request), pose }.encode()?;
        // Predict the EXACT normalized command sent to the host, not a local
        // Toolbelt with extra unsynchronized inventory or debug state.
        let (_, normalized) = Self::checked_input(&bytes)?;
        // A solo host can commit without a round trip; do not simulate its
        // world twice. Existing predictions must still be reconciled first.
        let predicted = self.local_actor != 0 || self.player_count() > 1 || self.local_pending.iter().any(|(_,_,predicted)|*predicted);
        if predicted {
            let known=self.barrier.inputs_at(round).into_iter().flat_map(|batch|batch.iter()).filter(|(id,_)|**id!=self.local_actor).map(|(&id,input)|Self::checked_input(&input.commands[0]).map(|(_,r)|(id,r))).collect::<Result<Vec<_>>>()?;
            worker.submit_prediction_known(round,self.local_actor,self.active_mask,normalized,known)?;
        }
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
                self.profile.outgoing.push();
                if self.outgoing.send((vec![host.clone()], packet)).is_err() { self.profile.outgoing.pop(); return Err(anyhow!("EOS transport stopped")); }
            }
        } else {
            self.barrier.submit(round, self.local_actor, Input { previous_hash: 0, commands: vec![bytes.clone()] })
                .map_err(|error| anyhow!("Local input rejected: {error:?}"))?;
        }
        if self.local_pending.is_empty() { self.wait_since = Instant::now(); }
        self.next_local_proposal=round.next();
        self.local_pending.push_back((round, bytes, predicted));
        Ok(())
    }
}

impl Drop for SessionBridge { fn drop(&mut self) { self.profile.record(format_args!("transport_end")); } }
