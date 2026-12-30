//! Count scene submissions on the host clock, independent of GPU and CPU cost.
use std::collections::VecDeque;

#[derive(Default)]
pub struct Cadence {
    times: VecDeque<f64>,
}

impl Cadence {
    pub const IDLE_MS: u32 = 500;

    /// Supply monotonic milliseconds once per successful scene frame.
    /// Multiple panels and repeated UI passes at one timestamp count once.
    pub fn record(&mut self, now: f64) {
        if let Some(&last) = self.times.back() {
            if now == last {
                return;
            }
            if now < last || now - last >= f64::from(Self::IDLE_MS) {
                self.times.clear();
            }
        }
        self.times.push_back(now);
        while self.times.len() > 2 && now - self.times[1] >= f64::from(Self::IDLE_MS) {
            self.times.pop_front();
        }
    }

    pub fn idle_in(&self, now: f64) -> f64 {
        let Some(last) = self.times.back() else {
            return 0.;
        };
        (last + f64::from(Self::IDLE_MS) - now).max(0.)
    }

    pub fn label(&self, now: f64) -> String {
        if self.idle_in(now) == 0. {
            return "Idle · 0 FPS".into();
        }
        if self.times.len() < 2 {
            return "— FPS".into();
        }
        let elapsed = self.times.back().unwrap() - self.times[0];
        let fps = (self.times.len() - 1) as f64 * 1000. / elapsed;
        format!("{fps:.1} FPS")
    }
}

#[cfg(test)]
mod tests {
    use super::Cadence;

    #[test]
    fn count_intervals_then_discard_idle_gaps() {
        let mut meter = Cadence::default();
        for i in 0..=60 {
            let now = i as f64 * 1000. / 60.;
            meter.record(now);
            meter.record(now);
        }
        assert_eq!(meter.label(1000.), "60.0 FPS");
        for i in 1..=15 {
            meter.record(1000. + i as f64 * 1000. / 30.);
        }
        assert_eq!(meter.label(1500.), "30.0 FPS");
        assert_eq!(meter.label(2000.), "Idle · 0 FPS");
        meter.record(3000.);
        assert_eq!(meter.label(3000.), "— FPS");
        meter.record(3025.);
        assert_eq!(meter.label(3025.), "40.0 FPS");
    }
}
