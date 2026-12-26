use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{self, NonNull};

use anyhow::{bail, Context, Result};

pub const MAX_PACKET_SIZE: usize = 1170;

#[repr(C)]
struct NativeSnapshot {
    local_id: [c_char; 33],
    owner_id: [c_char; 33],
    members: [[c_char; 33]; 4],
    count: u32,
    save_name: [c_char; 65],
    revision: [c_char; 17],
    ready: [u8; 4],
    member_names: [[c_char; 97]; 4],
    shaders: [u8; 4],
    running: u8,
}

extern "C" {
    fn vi_eos_start(
        product: *const c_char,
        sandbox: *const c_char,
        deployment: *const c_char,
        client: *const c_char,
        secret: *const c_char,
        output: *mut *mut c_void,
    ) -> *const c_char;
    fn vi_eos_stop(session: *mut c_void);
    fn vi_eos_shutdown();
    fn vi_eos_needs_reset(session: *const c_void) -> i32;
    fn vi_eos_create(session: *mut c_void, bucket: *const c_char) -> *const c_char;
    fn vi_eos_join(session: *mut c_void, bucket: *const c_char) -> *const c_char;
    fn vi_eos_current_lobby_id(session: *const c_void) -> *const c_char;
    fn vi_eos_reconnect(
        session: *mut c_void, bucket: *const c_char, exact_id: *const c_char,
        owner_id: *const c_char, join: i32, active: *mut i32,
    ) -> *const c_char;
    fn vi_eos_set_running(session: *mut c_void, running: i32) -> *const c_char;
    fn vi_eos_kick(session: *mut c_void, target: *const c_char) -> *const c_char;
    fn vi_eos_leave(session: *mut c_void) -> *const c_char;
    fn vi_eos_snapshot(session: *mut c_void, output: *mut NativeSnapshot) -> *const c_char;
    fn vi_eos_select_save(
        session: *mut c_void,
        name: *const c_char,
        revision: *const c_char,
    ) -> *const c_char;
    fn vi_eos_ready(session: *mut c_void, ready: i32) -> *const c_char;
    fn vi_eos_set_shaders(session: *mut c_void, shaders: u8) -> *const c_char;
    fn vi_eos_set_name(session: *mut c_void, name: *const c_char) -> *const c_char;
    fn vi_eos_send(
        session: *mut c_void,
        peer: *const c_char,
        data: *const u8,
        len: u32,
    ) -> *const c_char;
    fn vi_eos_receive(
        session: *mut c_void,
        peer: *mut c_char,
        data: *mut u8,
        len: *mut u32,
    ) -> *const c_char;
    fn vi_eos_send_visual(
        session: *mut c_void, peer: *const c_char, data: *const u8, len: u32,
    ) -> *const c_char;
    fn vi_eos_receive_visual(
        session: *mut c_void, peer: *mut c_char, data: *mut u8, len: *mut u32,
    ) -> *const c_char;
    fn vi_eos_send_voice(
        session: *mut c_void, peer: *const c_char, data: *const u8, len: u32,
    ) -> *const c_char;
    fn vi_eos_receive_voice(
        session: *mut c_void, peer: *mut c_char, data: *mut u8, len: *mut u32,
    ) -> *const c_char;
    fn vi_eos_send_chat(
        session: *mut c_void, peer: *const c_char, data: *const u8, len: u32,
    ) -> *const c_char;
    fn vi_eos_receive_chat(
        session: *mut c_void, peer: *mut c_char, data: *mut u8, len: *mut u32,
    ) -> *const c_char;
}

#[derive(Clone, Copy)]
enum Channel { Gameplay, Visual, Voice, Chat }

// Restricted game-client credentials are distributable, not server secrets.
// Cargo tracks option_env! changes; the values are never written to source files.
fn settings() -> Result<[CString; 5]> {
    let entries = [
        ("VI_EOS_PRODUCT_ID", option_env!("VI_EOS_PRODUCT_ID")),
        ("VI_EOS_SANDBOX_ID", option_env!("VI_EOS_SANDBOX_ID")),
        ("VI_EOS_DEPLOYMENT_ID", option_env!("VI_EOS_DEPLOYMENT_ID")),
        ("VI_EOS_CLIENT_ID", option_env!("VI_EOS_CLIENT_ID")),
        ("VI_EOS_CLIENT_SECRET", option_env!("VI_EOS_CLIENT_SECRET")),
    ];
    // Use one complete configuration, rather than mixing deployments and clients.
    let runtime_override = entries.iter().any(|(name, _)| std::env::var_os(name).is_some());
    let values = entries.map(|(name, embedded)| {
        let value = if runtime_override {
            std::env::var(name).with_context(|| format!("Set {name} for the EOS runtime override"))?
        } else {
            embedded.with_context(|| format!("Set {name} before building the EOS game client"))?.to_owned()
        };
        anyhow::ensure!(!value.trim().is_empty(), "{name} cannot be empty");
        CString::new(value).map_err(|_| anyhow::anyhow!("{name} contains a NUL byte"))
    });
    let [product, sandbox, deployment, client, secret] = values;
    Ok([product?, sandbox?, deployment?, client?, secret?])
}

// The bridge returns only static, null-terminated error strings.
fn status(result: *const c_char) -> Result<()> {
    if !result.is_null() {
        bail!("{}", unsafe { CStr::from_ptr(result) }.to_string_lossy());
    }
    Ok(())
}

// EOS is thread-affine. Place this guard before any client on the owning
// thread; it outlives every replacement platform and shuts down only at exit.
pub(crate) struct SdkLifetime;
impl Drop for SdkLifetime {
    fn drop(&mut self) {
        unsafe { vi_eos_shutdown() };
    }
}

pub fn connect_check() -> Result<()> {
    let _sdk = SdkLifetime;
    for attempt in 1..=2 {
        let client = LobbyClient::start()
            .with_context(|| format!("EOS Device ID check {attempt} failed"))?;
        println!("EOS Device ID sign-in {attempt}/2 succeeded");
        drop(client);
    }
    println!("EOS platform recreation succeeded without restarting the SDK");
    Ok(())
}

#[derive(Clone)]
pub struct LobbySnapshot {
    pub local_id: String,
    pub owner_id: String,
    pub members: Vec<String>,
    pub member_names: Vec<String>,
    pub member_shaders: [u8; 4],
    pub save_name: Option<String>,
    pub save_revision: Option<String>,
    pub ready_ids: Vec<String>,
    pub running: bool,
}

// EOS ticks, callbacks and destruction stay on the worker that initialized the platform.
// NonNull makes the client neither Send nor Sync.
pub struct LobbyClient(NonNull<c_void>);

impl LobbyClient {
    pub fn start() -> Result<Self> {
        let [product, sandbox, deployment, client, secret] = settings()?;
        let mut output = ptr::null_mut();
        status(unsafe {
            vi_eos_start(
                product.as_ptr(),
                sandbox.as_ptr(),
                deployment.as_ptr(),
                client.as_ptr(),
                secret.as_ptr(),
                &mut output,
            )
        })?;
        Ok(Self(
            NonNull::new(output).context("EOS SDK returned no session")?,
        ))
    }

    pub fn needs_reset(&self) -> bool {
        unsafe { vi_eos_needs_reset(self.0.as_ptr()) != 0 }
    }

    pub fn create(&mut self, code: &str) -> Result<()> {
        let bucket = lobby_bucket(code)?;
        status(unsafe { vi_eos_create(self.0.as_ptr(), bucket.as_ptr()) })
    }

    pub fn join(&mut self, code: &str) -> Result<()> {
        let bucket = lobby_bucket(code)?;
        status(unsafe { vi_eos_join(self.0.as_ptr(), bucket.as_ptr()) })
    }

    pub fn current_lobby_id(&self) -> Result<String> {
        let id = unsafe { vi_eos_current_lobby_id(self.0.as_ptr()) };
        anyhow::ensure!(!id.is_null(), "No active EOS lobby");
        Ok(unsafe { CStr::from_ptr(id) }.to_str()?.to_owned())
    }

    fn reconnect_exact(&mut self, ticket: &crate::main_menu::ReconnectTicket, join: bool) -> Result<bool> {
        anyhow::ensure!(ticket.valid(), "Invalid reconnect ticket");
        let bucket = lobby_bucket(&ticket.code)?;
        let lobby_id = CString::new(ticket.lobby_id.as_str())?;
        let owner_id = CString::new(ticket.owner_id.as_str())?;
        let mut active = 0;
        status(unsafe { vi_eos_reconnect(
            self.0.as_ptr(), bucket.as_ptr(), lobby_id.as_ptr(), owner_id.as_ptr(),
            i32::from(join), &mut active,
        ) })?;
        Ok(active != 0)
    }

    pub fn probe_reconnect(&mut self, ticket: &crate::main_menu::ReconnectTicket) -> Result<bool> {
        self.reconnect_exact(ticket, false)
    }

    pub fn join_reconnect(&mut self, ticket: &crate::main_menu::ReconnectTicket) -> Result<()> {
        anyhow::ensure!(self.reconnect_exact(ticket, true)?, "Прежнее лобби больше не доступно");
        Ok(())
    }

    /// Owner-only, independent of world selection and member readiness.
    pub fn set_running(&mut self, running: bool) -> Result<()> {
        status(unsafe { vi_eos_set_running(self.0.as_ptr(), i32::from(running)) })
    }

    pub fn kick(&mut self, id: &str) -> Result<()> {
        let id = CString::new(id).context("Invalid EOS player identity")?;
        status(unsafe { vi_eos_kick(self.0.as_ptr(), id.as_ptr()) })
    }

    pub fn leave(&mut self) -> Result<()> {
        status(unsafe { vi_eos_leave(self.0.as_ptr()) })
    }

    pub fn select_save(&mut self, label: &str) -> Result<()> {
        anyhow::ensure!(!label.trim().is_empty(), "Save name must not be empty");
        self.select_world(Some(label))
    }

    pub fn select_new_world(&mut self) -> Result<()> {
        self.select_world(None)
    }

    fn select_world(&mut self, label: Option<&str>) -> Result<()> {
        // A non-hex revision prefix distinguishes a generated world from any saved name.
        // Every selection receives a new revision, invalidating prior member readiness.
        let name = label.unwrap_or("Новый стандартный мир");
        let name = CString::new(&name[..name.floor_char_boundary(64)])?;
        let mut nonce = [0; 8];
        getrandom::fill(&mut nonce)
            .map_err(|error| anyhow::anyhow!("Could not generate world revision: {error}"))?;
        let nonce = u64::from_le_bytes(nonce);
        let revision = CString::new(if label.is_some() {
            format!("{nonce:016x}")
        } else {
            format!("n{:015x}", nonce & 0x0fff_ffff_ffff_ffff)
        })?;
        status(unsafe { vi_eos_select_save(self.0.as_ptr(), name.as_ptr(), revision.as_ptr()) })
    }

    pub fn ready(&mut self, ready: bool) -> Result<()> {
        status(unsafe { vi_eos_ready(self.0.as_ptr(), i32::from(ready)) })
    }

    pub fn set_shaders(&mut self, shaders: u8) -> Result<()> {
        status(unsafe { vi_eos_set_shaders(self.0.as_ptr(), shaders) })
    }

    pub fn set_name(&mut self, name: &str) -> Result<()> {
        let name = crate::main_menu::normalize_lobby_name(name);
        anyhow::ensure!(!name.is_empty(), "Player name must not be empty");
        let name = CString::new(name)?;
        status(unsafe { vi_eos_set_name(self.0.as_ptr(), name.as_ptr()) })
    }

    pub fn send(&mut self, peer: &str, data: &[u8]) -> Result<()> {
        self.send_packet(peer,data,Channel::Gameplay)
    }

    /// Cosmetic snapshots use a separate unreliable channel and never queue for delayed delivery.
    pub fn send_visual(&mut self, peer: &str, data: &[u8]) -> Result<()> {
        self.send_packet(peer,data,Channel::Visual)
    }

    pub fn send_voice(&mut self, peer: &str, data: &[u8]) -> Result<()> {
        self.send_packet(peer,data,Channel::Voice)
    }

    /// Reliable text, independent of world transfer and simulation traffic.
    pub fn send_chat(&mut self, peer: &str, data: &[u8]) -> Result<()> {
        self.send_packet(peer, data, Channel::Chat)
    }

    fn send_packet(&mut self, peer: &str, data: &[u8], channel: Channel) -> Result<()> {
        anyhow::ensure!(!data.is_empty() && data.len() <= MAX_PACKET_SIZE, "Invalid EOS packet length");
        let peer = CString::new(peer).context("Invalid EOS player identity")?;
        let send = match channel {
            Channel::Gameplay => vi_eos_send,
            Channel::Visual => vi_eos_send_visual,
            Channel::Voice => vi_eos_send_voice,
            Channel::Chat => vi_eos_send_chat,
        };
        status(unsafe { send(self.0.as_ptr(),peer.as_ptr(),data.as_ptr(),data.len() as u32) })
    }

    pub fn receive(&mut self) -> Result<Option<(String, Vec<u8>)>> {
        self.receive_packet(Channel::Gameplay)
    }

    pub fn receive_visual(&mut self) -> Result<Option<(String, Vec<u8>)>> {
        self.receive_packet(Channel::Visual)
    }

    pub fn receive_voice(&mut self) -> Result<Option<(String, Vec<u8>)>> {
        self.receive_packet(Channel::Voice)
    }

    pub fn receive_chat(&mut self) -> Result<Option<(String, Vec<u8>)>> {
        self.receive_packet(Channel::Chat)
    }

    fn receive_packet(&mut self, channel: Channel) -> Result<Option<(String, Vec<u8>)>> {
        let mut peer = [0; 33];
        let mut data = [0; MAX_PACKET_SIZE];
        let mut len = 0;
        let receive = match channel {
            Channel::Gameplay => vi_eos_receive,
            Channel::Visual => vi_eos_receive_visual,
            Channel::Voice => vi_eos_receive_voice,
            Channel::Chat => vi_eos_receive_chat,
        };
        status(unsafe { receive(self.0.as_ptr(),peer.as_mut_ptr(),data.as_mut_ptr(),&mut len) })?;
        if len == 0 { return Ok(None); }
        let data = data.get(..len as usize).context("EOS packet exceeded its receive buffer")?;
        Ok(Some((parse_id(&peer)?,data.to_vec())))
    }

    pub fn snapshot(&mut self) -> Result<Option<LobbySnapshot>> {
        let mut output = NativeSnapshot {
            local_id: [0; 33],
            owner_id: [0; 33],
            members: [[0; 33]; 4],
            count: 0,
            save_name: [0; 65],
            revision: [0; 17],
            ready: [0; 4],
            member_names: [[0; 97]; 4],
            shaders: [0; 4],
            running: 0,
        };
        status(unsafe { vi_eos_snapshot(self.0.as_ptr(), &mut output) })?;
        if output.count == 0 {
            return Ok(None);
        }
        let members = output
            .members
            .get(..output.count as usize)
            .context("EOS SDK returned too many lobby members")?;
        let members = members.iter().map(parse_id).collect::<Result<Vec<_>>>()?;
        let member_names = output.member_names[..members.len()].iter().map(|raw| {
            let bytes = raw.map(|value| value as u8);
            let end = bytes.iter().position(|byte| *byte == 0).unwrap_or(bytes.len());
            crate::main_menu::normalize_lobby_name(&String::from_utf8_lossy(&bytes[..end]))
        }).collect();
        let ready_ids = members
            .iter()
            .zip(output.ready)
            .filter(|(_, ready)| *ready != 0)
            .map(|(id, _)| id.clone())
            .collect();
        let save_name = parse_text(&output.save_name)?;
        let revision = parse_text(&output.revision)?;
        Ok(Some(LobbySnapshot {
            local_id: parse_id(&output.local_id)?,
            owner_id: parse_id(&output.owner_id)?,
            members,
            member_names,
            member_shaders: output.shaders,
            save_name: (!save_name.is_empty() && !revision.starts_with('n')).then_some(save_name),
            save_revision: (!revision.is_empty()).then_some(revision),
            ready_ids,
            running: output.running != 0,
        }))
    }
}

impl Drop for LobbyClient {
    fn drop(&mut self) {
        unsafe { vi_eos_stop(self.0.as_ptr()) };
    }
}

fn parse_id(raw: &[c_char; 33]) -> Result<String> {
    let id = parse_text(raw)?;
    anyhow::ensure!(!id.is_empty(), "EOS SDK returned an empty player identity");
    Ok(id)
}

fn parse_text<const N: usize>(raw: &[c_char; N]) -> Result<String> {
    let bytes = raw.map(|value| value as u8);
    Ok(CStr::from_bytes_until_nul(&bytes)?.to_str()?.into())
}

fn lobby_bucket(code: &str) -> Result<CString> {
    anyhow::ensure!(
        code.len() == 6
            && code
                .bytes()
                .all(|byte| byte.is_ascii_digit() || byte.is_ascii_uppercase()),
        "An EOS lobby code must be six uppercase letters or digits"
    );
    // Bucket prevents incompatible command schemas/rules from discovering
    // each other's lobbies even on a Rust-only rebuild of the same version.
    Ok(CString::new(format!("voxel-industry-v5-{}-{}-{code}",
        crate::lobby_transfer::GAME_WIRE_VERSION,
        vi_core::determinism::NETWORK_SIMULATION_RULES_VERSION))?)
}
