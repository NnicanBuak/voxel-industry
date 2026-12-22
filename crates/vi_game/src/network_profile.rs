//! Observational, session-scoped diagnostics. Never affects simulation or wire rules.
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

/// Manifest id is a shared random nonce, not an EOS player ID, credential or join code.
pub(crate) struct NetworkProfile {
    start: Instant,
    session: u64,
    actor: u32,
    pub incoming: QueueDepth,
    pub outgoing: QueueDepth,
}
impl NetworkProfile {
    pub fn new(session: u64, actor: u32, players: usize) -> Arc<Self> {
        let result = Arc::new(Self {
            start: Instant::now(),
            session,
            actor,
            incoming: QueueDepth::default(),
            outgoing: QueueDepth::default(),
        });
        result.record(format_args!("start players={players} schema=1"));
        result
    }
    fn identity(&self) -> impl std::fmt::Display + '_ {
        SessionIdentity {
            session: self.session,
            actor: self.actor,
        }
    }
    pub fn record(&self, args: std::fmt::Arguments<'_>) {
        log::info!(target: "vi_game::network_profile", "{} elapsed_ms={} {args}", self.identity(), self.start.elapsed().as_millis());
    }
}
struct SessionIdentity {
    session: u64,
    actor: u32,
}
impl std::fmt::Display for SessionIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let role = if self.actor == 0 { "host" } else { "guest" };
        write!(
            f,
            "session={:016x} actor={} role={role}",
            self.session, self.actor
        )
    }
}
impl Drop for NetworkProfile {
    fn drop(&mut self) {
        self.record(format_args!("session_end"));
    }
}

/// Queue depth is observational only; increment before publishing to the channel.
#[derive(Default)]
pub(crate) struct QueueDepth {
    count: AtomicUsize,
    peak: AtomicUsize,
}
impl QueueDepth {
    pub fn push(&self) {
        let next = self.count.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        self.peak.fetch_max(next, Ordering::Relaxed);
    }
    pub fn pop(&self) {
        // A test harness can directly inject a packet without the live producer.
        let _ = self
            .count
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(1))
            });
    }
    pub fn sample(&self) -> (usize, usize) {
        let count = self.count.load(Ordering::Relaxed);
        (count, self.peak.swap(count, Ordering::Relaxed).max(count))
    }
}

/// Fixed-size optional probe on the existing unreliable visual channel.
/// Older peers ignore these frames; silence is reported as missing samples.
const PROBE_PREFIX: &[u8; 3] = b"VP1";
pub(crate) fn probe_packet(manifest: u64, sequence: u64, reply: bool) -> [u8; 20] {
    let mut packet = [0; 20];
    packet[..3].copy_from_slice(PROBE_PREFIX);
    packet[3..11].copy_from_slice(&manifest.to_le_bytes());
    packet[11..19].copy_from_slice(&sequence.to_le_bytes());
    packet[19] = u8::from(reply);
    packet
}
pub(crate) fn decode_probe(manifest: u64, packet: &[u8]) -> Option<(u64, bool)> {
    if packet.len() != 20
        || !packet.starts_with(PROBE_PREFIX)
        || u64::from_le_bytes(packet[3..11].try_into().ok()?) != manifest
        || packet[19] > 1
    {
        return None;
    }
    Some((
        u64::from_le_bytes(packet[11..19].try_into().ok()?),
        packet[19] != 0,
    ))
}
#[derive(Default)]
pub(crate) struct PeerProbe {
    pending: Option<(u64, Instant)>,
    previous_rtt: Option<f64>,
    pub sent: u32,
    pub samples: u32,
    pub lost: u32,
    pub total_ms: f64,
    pub max_ms: f64,
    pub jitter_ms: f64,
    pub jitter_samples: u32,
}
impl PeerProbe {
    pub fn sent(&mut self, sequence: u64, now: Instant) {
        if self.pending.replace((sequence, now)).is_some() {
            self.lost += 1;
        }
        self.sent += 1;
    }
    pub fn reply(&mut self, sequence: u64, now: Instant) {
        let Some((expected, sent)) = self.pending else {
            return;
        };
        if sequence != expected {
            return;
        }
        self.pending = None;
        let rtt = now.saturating_duration_since(sent).as_secs_f64() * 1000.0;
        if let Some(previous) = self.previous_rtt.replace(rtt) {
            self.jitter_ms += (rtt - previous).abs();
            self.jitter_samples += 1;
        }
        self.samples += 1;
        self.total_ms += rtt;
        self.max_ms = self.max_ms.max(rtt);
    }
    pub fn report(&mut self, profile: &NetworkProfile, actor: usize) {
        profile.record(format_args!("probe peer_actor={actor} sent={} samples={} missed={} rtt_mean_ms={:.2} rtt_max_ms={:.2} rtt_jitter_mean_ms={:.2} jitter_samples={}",
            self.sent,self.samples,self.lost,self.total_ms/f64::from(self.samples.max(1)),self.max_ms,
            self.jitter_ms/f64::from(self.jitter_samples.max(1)), self.jitter_samples));
        self.sent = 0;
        self.samples = 0;
        self.lost = 0;
        self.total_ms = 0.0;
        self.max_ms = 0.0;
        self.jitter_ms = 0.0;
        self.jitter_samples = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    #[test]
    fn probe_identity_and_measurement() {
        let p = probe_packet(12, 5, false);
        assert_eq!(decode_probe(12, &p), Some((5, false)));
        assert_eq!(decode_probe(13, &p), None);
        assert_eq!(decode_probe(12, &p[..19]), None);
        let now = Instant::now();
        let mut stats = PeerProbe::default();
        stats.sent(5, now);
        stats.reply(8, now);
        stats.reply(5, now + Duration::from_millis(100));
        stats.sent(6, now);
        stats.reply(6, now + Duration::from_millis(130));
        stats.sent(7, now);
        stats.sent(8, now);
        assert_eq!(stats.samples, 2);
        assert_eq!(stats.lost, 1);
        assert!((stats.total_ms - 230.0).abs() < 0.001);
        assert!((stats.jitter_ms - 30.0).abs() < 0.001);
    }
    #[test]
    fn queue_stats_and_shared_session_identity() {
        let a = NetworkProfile::new(0x1234, 0, 3);
        let b = NetworkProfile::new(0x1234, 2, 3);
        let c = NetworkProfile::new(0x2345, 0, 3);
        a.incoming.push();
        a.incoming.push();
        a.incoming.pop();
        assert_eq!(a.incoming.sample(), (1, 2));
        assert_eq!(a.incoming.sample(), (1, 1));
        assert_eq!(
            a.identity().to_string(),
            "session=0000000000001234 actor=0 role=host"
        );
        assert_eq!(
            b.identity().to_string(),
            "session=0000000000001234 actor=2 role=guest"
        );
        assert_eq!(
            c.identity().to_string(),
            "session=0000000000002345 actor=0 role=host"
        );
    }
}
