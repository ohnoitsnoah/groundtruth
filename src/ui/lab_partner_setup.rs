//! Which provider, model and key the lab partner uses, and the window to change them.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};

use eframe::egui::{self, RichText};

use crate::Config;
use crate::assistant::{Gemini, Provider};
use crate::settings::{self, KeySource, ProviderKind, Settings};
use crate::ui::theme;

pub struct LabPartnerSetup {
    settings: Settings,
    path: Option<PathBuf>,
    /// `GEMINI_MODEL` from `.env`, used when no model was picked in the app.
    env_model: String,
    /// The key for each provider and where it came from. Read once at startup, because
    /// each read of the macOS Keychain can show a permission prompt.
    keys: BTreeMap<ProviderKind, (String, KeySource)>,
    /// Set when the credential store couldn't be read at all.
    store_error: Option<String>,

    pub open: bool,
    key_input: String,
    /// Result of the last save, remove or test, shown in the window: (ok, text).
    message: Option<(bool, String)>,
    test_rx: Option<Receiver<Result<(), String>>>,
}

impl LabPartnerSetup {
    pub fn new(config: &Config) -> Self {
        let path = Settings::default_path();
        let settings = path.as_deref().map(Settings::load).unwrap_or_default();
        let mut keys = BTreeMap::new();
        let mut store_error = None;
        for kind in ProviderKind::ALL {
            let stored = settings::load_key(kind).unwrap_or_else(|e| {
                store_error = Some(format!("{e:#}"));
                None
            });
            let env = std::env::var(kind.env_var()).ok();
            if let Some(k) = settings::resolve_key(stored, env) {
                keys.insert(kind, k);
            }
        }
        Self {
            settings,
            path,
            env_model: config.gemini_model.clone(),
            keys,
            store_error,
            open: false,
            key_input: String::new(),
            message: None,
            test_rx: None,
        }
    }

    pub fn kind(&self) -> ProviderKind {
        self.settings.provider
    }

    pub fn model(&self) -> String {
        let kind = self.kind();
        let env = (kind == ProviderKind::Gemini).then_some(self.env_model.as_str());
        self.settings.model(kind, env)
    }

    pub fn set_model(&mut self, model: String) {
        if model != self.model() {
            self.settings.models.insert(self.kind(), model);
            self.save_settings();
        }
    }

    /// True when the active provider has what it needs to answer.
    pub fn ready(&self) -> bool {
        self.keys.contains_key(&self.kind())
    }

    /// The provider to ask, or None until it is set up.
    pub fn provider(&self) -> Option<Box<dyn Provider>> {
        let (key, _) = self.keys.get(&self.kind())?;
        Some(match self.kind() {
            ProviderKind::Gemini => Box::new(Gemini { api_key: key.clone(), model: self.model() }),
        })
    }

    fn save_settings(&mut self) {
        if let Some(path) = &self.path
            && let Err(e) = self.settings.save(path)
        {
            self.message = Some((false, format!("Couldn't save settings: {e:#}")));
        }
    }

    fn save_key(&mut self) {
        let kind = self.kind();
        let key = self.key_input.trim().to_string();
        if key.is_empty() {
            return;
        }
        self.message = Some(match settings::save_key(kind, &key) {
            Ok(()) => (true, format!("Key saved in the {}.", settings::store_name())),
            Err(e) => (false, format!("Couldn't save the key ({e:#}). It will work until you close Ground Truth.")),
        });
        self.keys.insert(kind, (key, KeySource::Keychain));
        self.key_input.clear();
    }

    fn remove_key(&mut self) {
        let kind = self.kind();
        if let Err(e) = settings::delete_key(kind) {
            self.message = Some((false, format!("{e:#}")));
            return;
        }
        // Fall back to `.env`, if it has one.
        match settings::resolve_key(None, std::env::var(kind.env_var()).ok()) {
            Some(k) => {
                self.keys.insert(kind, k);
            }
            None => {
                self.keys.remove(&kind);
            }
        }
        self.message = Some((true, "Key removed.".into()));
    }

    fn start_test(&mut self, ctx: &egui::Context) {
        let Some(provider) = self.provider() else { return };
        let (tx, rx) = channel();
        self.test_rx = Some(rx);
        self.message = None;
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(provider.check().map_err(|e| format!("{e:#}")));
            ctx.request_repaint();
        });
    }

    /// The settings window. Call every frame; it shows only while `open`.
    pub fn window(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.test_rx
            && let Ok(res) = rx.try_recv()
        {
            self.message = Some(match res {
                Ok(()) => (true, format!("Connected. {} answered with {}.", self.kind().name(), self.model())),
                Err(e) => (false, e),
            });
            self.test_rx = None;
        }

        let mut open = self.open;
        egui::Window::new("Lab partner settings").open(&mut open).collapsible(false).resizable(false).default_width(420.0).show(ctx, |ui| {
            egui::Grid::new("ai_settings").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
                ui.label("Provider");
                let mut kind = self.kind();
                egui::ComboBox::from_id_salt("ai_provider").selected_text(kind.name()).show_ui(ui, |ui| {
                    for k in ProviderKind::ALL {
                        ui.selectable_value(&mut kind, k, k.name());
                    }
                });
                if kind != self.kind() {
                    self.settings.provider = kind;
                    self.message = None;
                    self.save_settings();
                }
                ui.end_row();

                ui.label("Model");
                let mut model = self.model();
                let mut models: Vec<String> = kind.models().iter().map(|m| m.to_string()).collect();
                if !models.contains(&model) {
                    models.insert(0, model.clone());
                }
                egui::ComboBox::from_id_salt("ai_model_setting").selected_text(&model).show_ui(ui, |ui| {
                    for m in models {
                        ui.selectable_value(&mut model, m.clone(), m);
                    }
                });
                self.set_model(model);
                ui.end_row();

                ui.label("API key");
                ui.label(match self.keys.get(&kind) {
                    Some((_, KeySource::Keychain)) => RichText::new(format!("Saved in the {}", settings::store_name())).color(theme::TEXT),
                    Some((_, KeySource::Env)) => RichText::new(format!("From {} in .env", kind.env_var())).color(theme::TEXT),
                    None => RichText::new("Not set").color(theme::ALERT),
                });
                ui.end_row();
            });

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let r = ui.add(egui::TextEdit::singleline(&mut self.key_input).password(true).hint_text("Paste a new key").desired_width(260.0));
                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui.add_enabled(!self.key_input.trim().is_empty(), egui::Button::new("Save key")).clicked() || enter) && !self.key_input.trim().is_empty() {
                    self.save_key();
                }
            });
            let (url, text) = self.kind().key_help();
            ui.hyperlink_to(text, url);
            if let Some(e) = &self.store_error {
                ui.label(RichText::new(format!("Couldn't use the key store: {e}. A key you save here lasts until you close Ground Truth.")).size(11.5).color(theme::ALERT));
            }

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let testing = self.test_rx.is_some();
                if ui.add_enabled(self.ready() && !testing, egui::Button::new("Test connection")).clicked() {
                    self.start_test(ui.ctx());
                }
                let saved = matches!(self.keys.get(&self.kind()), Some((_, KeySource::Keychain)));
                if ui.add_enabled(saved, egui::Button::new("Remove key")).clicked() {
                    self.remove_key();
                }
                if testing {
                    ui.add(egui::Spinner::new());
                }
            });
            if let Some((ok, text)) = &self.message {
                ui.add_space(4.0);
                ui.label(RichText::new(text).color(if *ok { theme::ACCENT } else { theme::ALERT }));
            }
            ui.add_space(4.0);
            ui.label(RichText::new("Keys stay on this computer and are only sent to the provider you pick.").size(11.5).color(theme::DIM));
        });
        self.open = open;
    }
}
