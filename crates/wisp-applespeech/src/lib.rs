//! On-device streaming speech recognition through macOS 26's `SpeechAnalyzer` / `SpeechTranscriber`,
//! behind the same [`StreamingAsrEngine`] trait as the other live engines.
//!
//! Unlike the Whisper/Parakeet engines this downloads **no model of ours** — Apple ships the recogniser
//! and fetches the per-language asset itself on first use — so it's a zero-download, low-power live
//! option on a Mac. The native work lives in `swift/WispSpeech.swift`; this is the safe Rust wrapper.
//!
//! macOS only; every other target compiles a stub whose [`is_available`] returns `false`. The pure
//! helpers ([`locale_for_language`], emission selection) live at the crate root so they compile and
//! test on every platform.

use std::collections::VecDeque;

/// Whether on-device Apple speech recognition can run here (macOS 26+). Always `false` off macOS.
#[cfg(not(target_os = "macos"))]
pub fn is_available() -> bool {
    false
}

#[cfg(target_os = "macos")]
pub use mac::{is_available, AppleSpeechEngine};

/// Maps a Wisp language code (`"en"`, `"zh"`, `"yue"`, `"auto"`, …) to the BCP-47 locale identifier the
/// Apple recogniser expects (`"en-US"`, `"zh-CN"`, `"zh-HK"`, …). `"auto"` is passed through so the
/// Swift side can resolve it to the system locale; an unknown bare code falls back to US English, while
/// an already region-qualified tag (e.g. `"en-GB"`) passes through verbatim.
pub fn locale_for_language(language: &str) -> String {
    let lower = language.trim().to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "auto" | "" => "auto",
        "en" => "en-US",
        "zh" | "cmn" => "zh-CN",
        // Cantonese: Apple ships its on-device asset under the Hong Kong Chinese locale.
        "yue" => "zh-HK",
        "ja" => "ja-JP",
        "ko" => "ko-KR",
        "es" => "es-ES",
        "fr" => "fr-FR",
        "de" => "de-DE",
        "it" => "it-IT",
        "pt" => "pt-BR",
        "ru" => "ru-RU",
        "ar" => "ar-SA",
        "hi" => "hi-IN",
        // Already a region-qualified tag (e.g. "en-GB", "zh-TW") — pass it through untouched.
        other if other.contains('-') => return language.trim().to_owned(),
        _ => "en-US",
    };
    mapped.to_owned()
}

/// One recognizer result: its text plus the true extent of the recognized speech, in milliseconds
/// from the start of the fed stream.
///
/// Apple's `result.range` is a cursor over the fed audio: the next utterance begins where the
/// previous one ended, and the end is padded by the endpoint latency. The attributed text carries
/// a per-word `audioTimeRange`, and the last word's end is the honest speech end (measured: real
/// pauses of 0.5/0.85/1.8 s surfaced as range gaps of 0.06/0.0/0.0 s, so the *start* is still the
/// utterance cursor and turns stay underivable from gaps). Stamping the segment with the word end
/// keeps the transcript clock honest even when the engine's endpointing lags.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
struct TimedText {
    text: String,
    t0_ms: u64,
    t1_ms: u64,
}

impl TimedText {
    /// Trims the text, clamps the span to an ordered non-negative range, and drops a result that
    /// carries no word at all (Apple emits punctuation-only hypotheses on noise, e.g. `"."` for
    /// 20 s of audio) so it can never become a caption row or a ghost partial.
    fn new(text: String, t0_ms: u64, t1_ms: u64) -> Option<Self> {
        let text = text.trim().to_owned();
        if !text.chars().any(char::is_alphanumeric) {
            return None;
        }
        Some(Self {
            text,
            t0_ms,
            t1_ms: t1_ms.max(t0_ms),
        })
    }
}

/// What to surface from the recogniser this poll. A finalised utterance takes priority; otherwise a
/// *changed* volatile partial; otherwise nothing — so an unchanged partial isn't re-emitted every frame.
// Used by the `mac` engine and the cross-platform `pure_tests`; off macOS the engine is absent, so the
// non-test lib build sees these as unused — allow it there rather than re-derive per platform.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
enum Emission {
    Final(TimedText),
    Partial(TimedText),
    Idle,
}

/// Picks the next [`Emission`] from the drained finals, the current volatile hypothesis, and the text
/// last emitted: a pending final (utterance boundary) wins; else a volatile that actually changed; else
/// idle. Emitting a final clears `last_partial`, so the next utterance's first partial always surfaces.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn select_emission(
    finals: &mut VecDeque<TimedText>,
    volatile: &mut Option<TimedText>,
    last_partial: &mut String,
) -> Emission {
    if let Some(item) = finals.pop_front() {
        last_partial.clear();
        return Emission::Final(item);
    }

    match volatile {
        Some(item) if item.text != *last_partial => {
            *last_partial = item.text.clone();
            Emission::Partial(item.clone())
        }
        _ => Emission::Idle,
    }
}

#[cfg(test)]
mod pure_tests {
    use super::*;

    #[test]
    fn locale_maps_known_codes_and_passes_through_qualified_tags() {
        assert_eq!(locale_for_language("en"), "en-US");
        assert_eq!(locale_for_language("zh"), "zh-CN");
        assert_eq!(locale_for_language("yue"), "zh-HK");
        assert_eq!(locale_for_language("ja"), "ja-JP");
        assert_eq!(locale_for_language("auto"), "auto");
        // Region-qualified tags pass through verbatim; unknown bare codes fall back to US English.
        assert_eq!(locale_for_language("en-GB"), "en-GB");
        assert_eq!(locale_for_language("zh-TW"), "zh-TW");
        assert_eq!(locale_for_language("tlh"), "en-US");
        // Case/whitespace-insensitive.
        assert_eq!(locale_for_language(" YUE "), "zh-HK");
    }

    /// A result with the given text and span, built through the same filter production uses.
    fn timed(text: &str, t0_ms: u64, t1_ms: u64) -> TimedText {
        TimedText::new(text.to_owned(), t0_ms, t1_ms).expect("meaningful text")
    }

    #[test]
    fn a_final_takes_priority_and_clears_the_partial_dedup() {
        let mut finals = VecDeque::from([timed("hello world", 0, 900)]);
        let mut volatile = Some(timed("hello", 0, 400));
        let mut last = "hello".to_owned();
        assert_eq!(
            select_emission(&mut finals, &mut volatile, &mut last),
            Emission::Final(timed("hello world", 0, 900))
        );
        assert!(last.is_empty(), "emitting a final resets the de-dup");
    }

    #[test]
    fn a_changed_volatile_emits_once_then_idles_until_it_changes() {
        let mut finals = VecDeque::new();
        let mut last = String::new();

        let mut first = Some(timed("how are", 100, 500));
        assert_eq!(
            select_emission(&mut finals, &mut first, &mut last),
            Emission::Partial(timed("how are", 100, 500))
        );
        // Same volatile again → no re-emit (de-duped).
        assert_eq!(
            select_emission(&mut finals, &mut first, &mut last),
            Emission::Idle
        );
        // Grown volatile → emits again.
        let mut grown = Some(timed("how are you", 100, 800));
        assert_eq!(
            select_emission(&mut finals, &mut grown, &mut last),
            Emission::Partial(timed("how are you", 100, 800))
        );
    }

    #[test]
    fn an_empty_volatile_is_idle() {
        let mut finals = VecDeque::new();
        let mut volatile = None;
        let mut last = String::new();
        assert_eq!(
            select_emission(&mut finals, &mut volatile, &mut last),
            Emission::Idle
        );
    }

    #[test]
    fn punctuation_only_and_empty_results_are_dropped() {
        // Live evidence: Apple emitted a volatile "." spanning 20 s of audio. It is not a caption.
        assert_eq!(TimedText::new(".".to_owned(), 66, 20_423), None);
        assert_eq!(TimedText::new("  ".to_owned(), 0, 0), None);
        assert_eq!(TimedText::new("…".to_owned(), 0, 0), None);
    }

    #[test]
    fn a_span_is_trimmed_and_ordered() {
        let item = TimedText::new("  Hello  ".to_owned(), 200, 100).expect("meaningful");
        assert_eq!(item.text, "Hello");
        assert_eq!(
            (item.t0_ms, item.t1_ms),
            (200, 200),
            "end never precedes start"
        );
    }
}

// `apple_speech_real` (set by build.rs) gates this to builds that compiled the genuine macOS-26 shim;
// on an older SDK we link the unavailable stub, where asserting availability would (correctly) fail.
#[cfg(all(test, target_os = "macos", apple_speech_real))]
mod tests {
    /// Calling across the FFI proves the Swift shim links (static lib + Speech/AVFoundation frameworks +
    /// Swift runtime) and runs; on the build machine (macOS 26+) it should report available.
    #[test]
    fn reports_availability_on_this_os() {
        assert!(
            super::is_available(),
            "macOS 26+ should report Apple on-device speech available"
        );
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use std::collections::VecDeque;
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::time::Duration;

    use wisp_core::engine::{StreamingAsrEngine, StreamingResult};
    use wisp_core::error::{Result, WispError};

    use super::{select_emission, Emission, TimedText};

    /// The mono rate fed to the shim; the Swift side resamples it to the analyzer's native format.
    const INPUT_RATE: u32 = 16_000;

    extern "C" {
        fn wisp_applespeech_available() -> bool;
        fn wisp_applespeech_start(
            locale: *const c_char,
            ctx: *mut c_void,
            callback: extern "C" fn(*mut c_void, *const c_char, bool, f64, f64),
        ) -> *mut c_void;
        fn wisp_applespeech_feed(handle: *mut c_void, samples: *const f32, count: usize, rate: f64);
        fn wisp_applespeech_stop(handle: *mut c_void);
    }

    /// Whether on-device Apple speech recognition can run here (macOS 26+).
    pub fn is_available() -> bool {
        unsafe { wisp_applespeech_available() }
    }

    /// The C callback the Swift shim invokes for each (partial/final) result. `start_secs`/`end_secs`
    /// are the recognized speech's true extent on the fed stream's timeline. `ctx` is a leaked
    /// `Sender<Event>` — see [`AppleSpeechEngine::new`] for why it is intentionally never freed.
    extern "C" fn on_result(
        ctx: *mut c_void,
        text: *const c_char,
        is_final: bool,
        start_secs: f64,
        end_secs: f64,
    ) {
        if ctx.is_null() || text.is_null() {
            return;
        }
        let tx = unsafe { &*(ctx as *const Sender<Event>) };
        let text = unsafe { CStr::from_ptr(text) }
            .to_string_lossy()
            .into_owned();
        let to_ms = |secs: f64| -> u64 {
            if secs.is_finite() {
                (secs.max(0.0) * 1000.0).round() as u64
            } else {
                0
            }
        };
        let _ = tx.send(Event {
            text,
            is_final,
            t0_ms: to_ms(start_secs),
            t1_ms: to_ms(end_secs),
        });
    }

    struct Event {
        text: String,
        is_final: bool,
        /// Recognized speech's true start/end, ms from the fed stream's start.
        t0_ms: u64,
        t1_ms: u64,
    }

    /// A live [`StreamingAsrEngine`] backed by the Apple recogniser. Results arrive asynchronously on the
    /// shim's thread and are drained, on the pull-based [`accept_waveform`](Self::accept_waveform), into
    /// Wisp's partial/final model: a final segment ends an utterance (`is_endpoint`), the in-progress
    /// volatile text is the partial (emitted only when it changes).
    pub struct AppleSpeechEngine {
        handle: *mut c_void,
        events: Receiver<Event>,
        /// Final segments waiting to be surfaced one-per-call as endpoints.
        finals: VecDeque<TimedText>,
        /// The current in-progress (volatile) hypothesis.
        volatile: Option<TimedText>,
        /// The partial text last emitted, so an unchanged volatile isn't re-sent every frame.
        last_partial: String,
        /// True speech span of the result `accept_waveform` returned last, for the pipeline.
        last_span: Option<(Duration, Duration)>,
    }

    // The handle is a heap session owned solely by this engine; the `Receiver` is `Send`. The shim only
    // touches the handle/ctx, never Rust state, so moving the engine across threads is sound.
    unsafe impl Send for AppleSpeechEngine {}

    impl AppleSpeechEngine {
        /// Starts a recogniser for `locale` (BCP-47, e.g. `en-US`, `zh-CN`, `zh-HK`, or `auto` for the
        /// system locale). Errors if the OS is too old for the API.
        pub fn new(locale: &str) -> Result<Self> {
            if !is_available() {
                return Err(WispError::Engine(
                    "Apple on-device speech needs macOS 26 or newer".to_owned(),
                ));
            }

            let (tx, events) = channel::<Event>();
            // The shim holds this `ctx` for the session's lifetime and its result Task may fire the
            // callback briefly *after* `stop`, so freeing the `Sender` on drop would risk a use-after-free.
            // It is one small allocation per session, so we leak it deliberately rather than race.
            let ctx = Box::into_raw(Box::new(tx)) as *mut c_void;

            let locale_c = CString::new(locale).unwrap_or_default();
            let handle = unsafe { wisp_applespeech_start(locale_c.as_ptr(), ctx, on_result) };
            if handle.is_null() {
                return Err(WispError::Engine(
                    "Apple on-device speech is unavailable".to_owned(),
                ));
            }

            Ok(Self {
                handle,
                events,
                finals: VecDeque::new(),
                volatile: None,
                last_partial: String::new(),
                last_span: None,
            })
        }

        /// Drains every result the shim has delivered into `finals` / `volatile`. A result with no
        /// word (punctuation-only, empty) is dropped by [`TimedText::new`].
        fn drain(&mut self) {
            while let Ok(event) = self.events.try_recv() {
                let timed = TimedText::new(event.text, event.t0_ms, event.t1_ms);
                if event.is_final {
                    if let Some(item) = timed {
                        self.finals.push_back(item);
                    }
                    self.volatile = None;
                } else {
                    self.volatile = timed;
                }
            }
        }
    }

    impl StreamingAsrEngine for AppleSpeechEngine {
        fn accept_waveform(&mut self, sample_rate: u32, samples: &[f32]) -> StreamingResult {
            if !samples.is_empty() {
                unsafe {
                    wisp_applespeech_feed(
                        self.handle,
                        samples.as_ptr(),
                        samples.len(),
                        f64::from(sample_rate),
                    );
                }
            }

            self.drain();

            let emission =
                select_emission(&mut self.finals, &mut self.volatile, &mut self.last_partial);
            let (result, span) = match emission {
                Emission::Final(item) => (
                    StreamingResult::new(item.text, true),
                    Some((item.t0_ms, item.t1_ms)),
                ),
                Emission::Partial(item) => (
                    StreamingResult::new(item.text, false),
                    Some((item.t0_ms, item.t1_ms)),
                ),
                Emission::Idle => (StreamingResult::new(String::new(), false), None),
            };
            self.last_span =
                span.map(|(t0, t1)| (Duration::from_millis(t0), Duration::from_millis(t1)));
            result
        }

        fn last_result_span(&self) -> Option<(Duration, Duration)> {
            self.last_span
        }

        fn input_sample_rate(&self) -> u32 {
            INPUT_RATE
        }

        fn reset(&mut self) {
            self.finals.clear();
            self.volatile = None;
            self.last_partial.clear();
            self.last_span = None;
        }
    }

    impl Drop for AppleSpeechEngine {
        fn drop(&mut self) {
            unsafe { wisp_applespeech_stop(self.handle) };
        }
    }
}
