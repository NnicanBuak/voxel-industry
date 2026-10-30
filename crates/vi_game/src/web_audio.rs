//! Browser counterpart of the native suit loops. Playback starts with a user click.
use base64::Engine;
use web_sys::HtmlAudioElement;

pub struct SuitAudio {
    breathing: HtmlAudioElement,
    movement: HtmlAudioElement,
    unlocked: bool,
    active: bool,
    movement_gain: f64,
    vibrations: [HtmlAudioElement; 8],
    tracker: crate::vibrations::Tracker,
    mix: crate::vibrations::Mix,
}

fn track(bytes: &[u8]) -> Result<HtmlAudioElement, wasm_bindgen::JsValue> {
    let mime = if bytes.starts_with(b"OggS") { "audio/ogg" } else { "audio/wav" };
    let url = format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes));
    let audio = HtmlAudioElement::new_with_src(&url)?;
    audio.set_loop(true);
    audio.set_volume(0.0);
    Ok(audio)
}

fn play(track: &HtmlAudioElement) {
    if let Ok(promise) = track.play() {
        wasm_bindgen_futures::spawn_local(async move {
            if let Err(error) = wasm_bindgen_futures::JsFuture::from(promise).await {
                log::debug!("browser suit audio: {error:?}");
            }
        });
    }
}

impl SuitAudio {
    pub fn new() -> Option<Self> {
        Some(Self {
            breathing: track(include_bytes!("../../../assets/audio/suit_breathing_loop.ogg")).ok()?,
            movement: track(include_bytes!("../../../assets/audio/suit_movement_loop.ogg")).ok()?,
            vibrations: [
                track(include_bytes!("../../../assets/audio/suit_drill.ogg")).ok()?,
                track(include_bytes!("../../../assets/audio/suit_conveyor.ogg")).ok()?,
                track(include_bytes!("../../../assets/audio/suit_tool.ogg")).ok()?,
                track(include_bytes!("../../../assets/audio/suit_impact.ogg")).ok()?,
                track(include_bytes!("../../../assets/audio/suit_jetpack.ogg")).ok()?,
                track(include_bytes!("../../../assets/audio/suit_collision.ogg")).ok()?,
                track(include_bytes!("../../../assets/audio/suit_jump.ogg")).ok()?,
                track(include_bytes!("../../../assets/audio/suit_landing.ogg")).ok()?,
            ],
            tracker: Default::default(), mix: Default::default(),
            unlocked: false, active: false, movement_gain: 0.0,
        })
    }

    /// Called directly by a click handler to satisfy browser autoplay restrictions.
    pub fn unlock(&mut self) {
        self.unlocked = true;
        play(&self.breathing);
        play(&self.movement);
        for track in &self.vibrations { play(track); }
        self.active = true;
    }

    pub fn update(&mut self, active: bool, moving: bool, dt: f32, volume: f32, game: &crate::game::Game, primary: bool, secondary: bool) -> crate::vibrations::Vibrations {
        if !active { self.pause(); return Default::default(); }
        if !self.unlocked { return Default::default(); }
        if !self.active {
            play(&self.breathing);
            play(&self.movement);
        for track in &self.vibrations { play(track); }
            self.active = true;
        }
        let signal = self.tracker.sample(game, primary, secondary, dt);
        let targets = self.mix.update(&signal, dt);
        self.vibrations[2].set_playback_rate(f64::from(self.mix.tool_rate));
        for (track, gain) in self.vibrations.iter().zip(targets) {
            track.set_volume(f64::from((gain * volume.clamp(0.0, 1.0)).clamp(0.0, 1.0)));
        }
        let target = if moving { 0.30 } else { 0.0 };
        self.movement_gain += (target - self.movement_gain) * (1.0 - (-f64::from(dt.max(0.0)) / 0.08).exp());
        self.breathing.set_volume(0.05625 * f64::from(volume.clamp(0.0, 1.0)));
        self.movement.set_volume(self.movement_gain.clamp(0.0, 1.0) * f64::from(volume.clamp(0.0, 1.0)));
        signal
    }

    pub fn pause(&mut self) {
        let _ = self.breathing.pause();
        let _ = self.movement.pause();
        for track in &self.vibrations { let _ = track.pause(); }
        self.mix = Default::default();
        for track in &self.vibrations { track.set_volume(0.0); }
        self.movement_gain = 0.0;
        self.movement.set_volume(0.0);
        self.active = false;
    }
}
