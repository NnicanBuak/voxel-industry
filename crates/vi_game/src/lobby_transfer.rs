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
        (1, 80) => {
            let size = u32::from_le_bytes(packet[12..16].try_into().ok()?) as usize;
            (1..=MAX_SAVE).contains(&size).then(|| Frame::Begin(Manifest {
                id,
                size,
                hash: packet[16..48].try_into().unwrap(),
                context: packet[48..80].try_into().unwrap(),
            }))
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
