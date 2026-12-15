//! Documented world.sav container: JSON header, SVDAG geometry and JSON game state.
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"VIWSAV\r\n";
pub const VERSION: u32 = 6;
pub const RAIL_VERSION: u32 = 8;
const MAX_HEADER: usize = 1024 * 1024;
const MAX_SECTION: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Debug)]
pub struct Incompatible(pub String);
impl std::fmt::Display for Incompatible {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Incompatible {}

pub struct Document {
    pub version: u32,
    pub header: Vec<u8>,
    pub sections: Vec<Vec<u8>>,
}
pub const TAGS: [[u8; 4]; 5] = [*b"CONF", *b"SVDG", *b"MACH", *b"WRLD", *b"PLYR"];

/// Read the small checksummed header without decompressing the geometry or game state.
pub fn read_header(path: &Path) -> Result<(u32, Vec<u8>)> {
    header(&mut std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?)
}

fn header(reader: &mut impl Read) -> Result<(u32, Vec<u8>)> {
    let mut prefix = [0; 16];
    reader
        .read_exact(&mut prefix)
        .context("reading world.sav header")?;
    ensure!(&prefix[..8] == MAGIC, "invalid world.sav signature");
    let version = u32::from_le_bytes(prefix[8..12].try_into()?);
    if !matches!(version, VERSION | RAIL_VERSION) {
        return Err(Incompatible(format!("Версия сохранения {version} не поддерживается")).into());
    }
    let len = u32::from_le_bytes(prefix[12..16].try_into()?) as usize;
    ensure!(len <= MAX_HEADER, "oversized world.sav header");
    let mut data = vec![0; len];
    reader.read_exact(&mut data)?;
    let mut checksum = [0; 32];
    reader.read_exact(&mut checksum)?;
    let mut hash = Sha256::new();
    hash.update(prefix);
    hash.update(&data);
    ensure!(
        &hash.finalize()[..] == checksum,
        "world.sav header checksum mismatch"
    );
    Ok((version, data))
}

pub fn encode(version: u32, header: &[u8], sections: &[Vec<u8>; 5]) -> Result<Vec<u8>> {
    ensure!(matches!(version, VERSION | RAIL_VERSION), "unsupported world.sav version");
    ensure!(header.len() <= MAX_HEADER, "oversized world.sav header");
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    out.extend_from_slice(header);
    let checksum = Sha256::digest(&out);
    out.extend_from_slice(&checksum);
    for (tag, raw) in TAGS.iter().zip(sections) {
        ensure!(
            raw.len() as u64 <= MAX_SECTION,
            "oversized world.sav section"
        );
        let packed =
            zstd::encode_all(raw.as_slice(), 3).context("compressing world.sav section")?;
        out.extend_from_slice(tag);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        out.extend_from_slice(&(packed.len() as u64).to_le_bytes());
        out.extend_from_slice(&Sha256::digest(raw));
        out.extend_from_slice(&packed);
    }
    Ok(out)
}

fn read_section(reader: &mut impl Read, tag: &[u8; 4], raw_limit: u64) -> Result<Vec<u8>> {
    let mut descriptor = [0; 56];
    reader.read_exact(&mut descriptor)?;
    ensure!(&descriptor[..4] == tag, "missing world.sav section");
    if u32::from_le_bytes(descriptor[4..8].try_into()?) != 1 {
        return Err(Incompatible("Метод сжатия сохранения не поддерживается".into()).into());
    }
    let raw_len = u64::from_le_bytes(descriptor[8..16].try_into()?);
    let packed_len = u64::from_le_bytes(descriptor[16..24].try_into()?);
    ensure!(
        raw_len <= raw_limit && packed_len <= MAX_SECTION,
        "oversized world.sav section"
    );
    let mut packed = Vec::new();
    reader.take(packed_len).read_to_end(&mut packed)?;
    ensure!(
        packed.len() as u64 == packed_len,
        "truncated world.sav section"
    );
    let decoder = zstd::stream::read::Decoder::new(&packed[..])?;
    let mut raw = Vec::new();
    decoder.take(raw_len + 1).read_to_end(&mut raw)?;
    ensure!(
        raw.len() as u64 == raw_len,
        "world.sav section length mismatch"
    );
    ensure!(
        &Sha256::digest(&raw)[..] == &descriptor[24..56],
        "world.sav section checksum mismatch"
    );
    Ok(raw)
}

pub fn read_configuration(path: &Path) -> Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)?;
    header(&mut file)?;
    let config = read_section(&mut file, b"CONF", MAX_HEADER as u64)?;
    ensure!(config.len() <= MAX_HEADER, "oversized World Config");
    Ok(config)
}

pub fn decode(bytes: &[u8]) -> Result<Document> {
    decode_bounded(bytes, MAX_SECTION * TAGS.len() as u64)
}

pub fn decode_bounded(bytes: &[u8], mut remaining_raw: u64) -> Result<Document> {
    let mut cursor = std::io::Cursor::new(bytes);
    let (version, header) = header(&mut cursor)?;
    let mut sections = Vec::new();
    for tag in &TAGS {
        let section = read_section(&mut cursor, tag, MAX_SECTION.min(remaining_raw))?;
        remaining_raw -= section.len() as u64;
        sections.push(section);
    }
    ensure!(
        cursor.position() as usize == bytes.len(),
        "trailing world.sav data"
    );
    Ok(Document { version, header, sections })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sections_round_trip_and_corruption_is_rejected() {
        let bytes = encode(
            VERSION,
            br#"{"seed":1969}"#,
            &std::array::from_fn(|i| vec![i as u8; 32]),
        )
        .unwrap();
        let doc = decode(&bytes).unwrap();
        assert!(decode_bounded(&bytes, 159).is_err());
        assert!(decode_bounded(&bytes, 160).is_ok());
        assert_eq!(doc.version, VERSION);
        assert_eq!(doc.sections[1], vec![1; 32]);
        assert_eq!(doc.sections[4], vec![4; 32]);
        for i in [0, 8, 12, 16, 32, bytes.len() - 1] {
            let mut bad = bytes.clone();
            bad[i] ^= 255;
            assert!(decode(&bad).is_err(), "byte {i}");
        }
        for len in [0, 7, 15, 48, bytes.len() - 1] {
            assert!(decode(&bytes[..len]).is_err());
        }
        let mut trailing = bytes;
        trailing.push(0);
        assert!(decode(&trailing).is_err());
    }
}
