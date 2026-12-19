/* classifier.js — offline "vibe" classifier for My Music
 *
 * Sorts songs into Chill / Mid-Tempo / High Energy by measuring the audio itself.
 * Runs entirely in the browser. No network, no libraries.
 *
 * Public API (window.VibeClassifier):
 *   VERSION                      bump to force every song to be re-analysed
 *   analyze(audioBuffer)         -> Promise<features | null>
 *   scoreOf(features, calib)     -> energy score 0..100
 *   classify(features, calib)    -> 0 (chill) | 1 (mid) | 2 (high)
 *   describe(features, calib)    -> { score, parts: [{name, value, raw}] } for the Fix dialog
 *   calibrate(samples, calib)    -> new calib learned from the user's corrections
 *   defaultCalib()               -> fresh default weights + thresholds
 */
(function (global) {
  'use strict';

  var VERSION = 2;

  var N = 2048;          // FFT frame size
  var HOP = 512;         // hop between frames (~86 frames/sec at 44.1 kHz)
  var SEG_SEC = 20;      // analyse three 20 s windows (25%, 50%, 75% into the song)
  var FULL_SEC = 70;     // songs shorter than this are analysed whole

  var FEATURE_NAMES = ['Loudness', 'Brightness', 'Punch', 'Busyness', 'Tempo'];

  // Soft (sigmoid) scaling per feature: value at the midpoint -> 0.5.
  // Sigmoids never saturate to a flat 0/1, so every feature keeps some influence
  // and the learned weights can always use it.
  var SHAPE = [
    { mid: -21, s: 4.5 },   // perceived loudness (A-weighted dBFS)
    { mid: 2200, s: 650 },  // spectral centroid (Hz): how bright / bitey the sound is
    { mid: 0.07, s: 0.03 }, // spectral flux: how hard the sound "hits"
    { mid: 2.6, s: 0.9 },   // onsets per second: how busy the rhythm is
    { mid: 110, s: 22 }     // tempo (BPM, folded into 70-180)
  ];

  var DEFAULT_W = [0.25, 0.2, 0.2, 0.2, 0.15];
  var DEFAULT_T1 = 40;  // score below this  -> Chill
  var DEFAULT_T2 = 60;  // score at/above this -> High Energy

  function defaultCalib() {
    return { w: DEFAULT_W.slice(), t1: DEFAULT_T1, t2: DEFAULT_T2, n: 0 };
  }

  // ---------- FFT (radix-2, in place) ----------
  function FFT(n) {
    this.n = n;
    var levels = Math.round(Math.log(n) / Math.LN2);
    this.rev = new Uint16Array(n);
    for (var i = 0; i < n; i++) {
      this.rev[i] = (this.rev[i >> 1] >> 1) | ((i & 1) << (levels - 1));
    }
    this.cos = new Float32Array(n / 2);
    this.sin = new Float32Array(n / 2);
    for (var k = 0; k < n / 2; k++) {
      this.cos[k] = Math.cos((2 * Math.PI * k) / n);
      this.sin[k] = Math.sin((2 * Math.PI * k) / n);
    }
  }
  FFT.prototype.run = function (re, im) {
    var n = this.n, rev = this.rev, cs = this.cos, sn = this.sin;
    var i, j, k, t;
    for (i = 0; i < n; i++) {
      j = rev[i];
      if (j > i) {
        t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (var size = 2; size <= n; size <<= 1) {
      var half = size >> 1, step = n / size;
      for (i = 0; i < n; i += size) {
        for (j = i, k = 0; j < i + half; j++, k += step) {
          var l = j + half;
          var tre = re[l] * cs[k] + im[l] * sn[k];
          var tim = -re[l] * sn[k] + im[l] * cs[k];
          re[l] = re[j] - tre; im[l] = im[j] - tim;
          re[j] += tre; im[j] += tim;
        }
      }
    }
  };

  // ---------- precomputed tables ----------
  var fft = null, win = null, aWeight = null, tableRate = 0;

  function prepare(sr) {
    if (fft && tableRate === sr) return;
    tableRate = sr;
    fft = new FFT(N);
    win = new Float32Array(N);
    for (var i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1));
    // A-weighting as a linear POWER weight per bin (ears are less sensitive to deep bass / extreme treble)
    aWeight = new Float32Array(N / 2);
    function ra(f) {
      var f2 = f * f;
      return (148693636 * f2 * f2) /
        ((f2 + 424.36) * Math.sqrt((f2 + 11599.29) * (f2 + 544496.41)) * (f2 + 148693636));
    }
    var ref = ra(1000);
    for (var k = 1; k < N / 2; k++) {
      var a = ra((k * sr) / N) / ref;
      aWeight[k] = a * a;
    }
  }

  function tick() { return new Promise(function (r) { setTimeout(r, 0); }); }

  // ---------- one audio segment -> raw measurements ----------
  function analyzeSegment(x, sr) {
    var nFrames = Math.floor((x.length - N) / HOP) + 1;
    if (nFrames < 16) return null;

    var re = new Float32Array(N), im = new Float32Array(N);
    var prev = new Float32Array(N / 2);
    var env = new Float32Array(nFrames);
    var db = new Float32Array(nFrames);
    var cent = new Float32Array(nFrames);
    var kLo = Math.max(2, Math.round((40 * N) / sr));
    var kHi = Math.min(N / 2 - 1, Math.round((8000 * N) / sr));

    for (var f = 0; f < nFrames; f++) {
      var off = f * HOP, i;
      for (i = 0; i < N; i++) { re[i] = x[off + i] * win[i]; im[i] = 0; }
      fft.run(re, im);

      var pw = 0, cNum = 0, cDen = 0, flux = 0;
      for (var k = 1; k < N / 2; k++) {
        var m = Math.sqrt(re[k] * re[k] + im[k] * im[k]);
        var a = (m * 4) / N;
        pw += aWeight[k] * a * a * 0.5;
        cNum += k * m;
        cDen += m;
        var lm = Math.log(1 + 1000 * a);
        if (f > 0 && k >= kLo && k <= kHi) {
          var d = lm - prev[k];
          if (d > 0) flux += d;
        }
        prev[k] = lm;
      }
      db[f] = 10 * Math.log10(pw / 1.5 + 1e-12);
      cent[f] = cDen > 0 ? (cNum / cDen) * (sr / N) : 0;
      env[f] = f > 0 ? flux / (kHi - kLo + 1) : 0;
    }

    // Aggregate over "active" frames (skip near-silence)
    var act = 0, dbS = 0, cS = 0, fS = 0;
    for (var q = 1; q < nFrames; q++) {
      if (db[q] > -55) { act++; dbS += db[q]; cS += cent[q]; fS += env[q]; }
    }
    if (act < nFrames * 0.1) return null;

    // Onset envelope: subtract a ~1 s moving average, then keep the positive part
    var frameRate = sr / HOP;
    var w = Math.round(frameRate * 0.5);
    var det = new Float32Array(nFrames);
    var run = 0, cnt = 0, lo = 0, hi = -1;
    for (var t = 0; t < nFrames; t++) {
      while (hi < Math.min(nFrames - 1, t + w)) { hi++; run += env[hi]; cnt++; }
      while (lo < t - w) { run -= env[lo]; lo++; cnt--; }
      var v = env[t] - run / cnt;
      det[t] = v > 0 ? v : 0;
    }

    // Onset count: local maxima above an adaptive threshold, at least 0.1 s apart
    var mean = 0, sq = 0;
    for (var u = 0; u < nFrames; u++) { mean += det[u]; sq += det[u] * det[u]; }
    mean /= nFrames;
    var sd = Math.sqrt(Math.max(0, sq / nFrames - mean * mean));
    var thr = mean + 0.5 * sd;
    var minGap = Math.round(frameRate * 0.1);
    var onsets = 0, last = -1e9, r = 4;
    for (var p = r; p < nFrames - r; p++) {
      if (det[p] <= thr) continue;
      var isMax = true;
      for (var z = -r; z <= r; z++) { if (det[p + z] > det[p]) { isMax = false; break; } }
      if (isMax && p - last >= minGap) { onsets++; last = p; }
    }

    // Tempo: autocorrelation of the onset envelope (60-200 BPM)
    var minLag = Math.floor((frameRate * 60) / 200);
    var maxLag = Math.min(nFrames - 2, Math.ceil((frameRate * 60) / 60));
    var acf = new Float32Array(maxLag + 2);
    var e0 = 0;
    for (var a0 = 0; a0 < nFrames; a0++) e0 += det[a0] * det[a0];
    if (e0 > 0) {
      for (var lag = minLag - 1; lag <= maxLag + 1 && lag < nFrames; lag++) {
        var s = 0;
        for (var j = 0; j + lag < nFrames; j++) s += det[j] * det[j + lag];
        acf[lag] = s / e0;
      }
    }

    return {
      activeFrames: act,
      dbSum: dbS, centSum: cS, fluxSum: fS,
      onsets: onsets, seconds: nFrames / frameRate,
      acf: acf, minLag: minLag, maxLag: maxLag, frameRate: frameRate
    };
  }

  function pickTempo(acfSum, minLag, maxLag, frameRate) {
    var best = -1, bestV = 0;
    for (var l = minLag + 1; l < maxLag; l++) {
      var v = acfSum[l];
      if (!(v > acfSum[l - 1] && v >= acfSum[l + 1])) continue;
      var bpm = (60 * frameRate) / l;
      var oct = Math.log(bpm / 120) / Math.LN2;
      var wv = v * Math.exp(-0.5 * (oct / 0.7) * (oct / 0.7)); // gentle bias toward 120 BPM
      if (wv > bestV) { bestV = wv; best = l; }
    }
    if (best < 0) return { bpm: null, pulse: 0 };
    var y0 = acfSum[best - 1], y1 = acfSum[best], y2 = acfSum[best + 1];
    var den = y0 - 2 * y1 + y2;
    var shift = den !== 0 ? (0.5 * (y0 - y2)) / den : 0;
    if (shift > 0.5 || shift < -0.5) shift = 0;
    return { bpm: (60 * frameRate) / (best + shift), pulse: acfSum[best] };
  }

  // ---------- public: analyse a decoded AudioBuffer ----------
  async function analyze(audioBuffer) {
    var sr = audioBuffer.sampleRate;
    var total = audioBuffer.length;
    var chs = audioBuffer.numberOfChannels;
    prepare(sr);

    var segLen = Math.round(SEG_SEC * sr);
    var starts;
    if (total <= FULL_SEC * sr) {
      starts = [0];
      segLen = total;
    } else {
      starts = [0.25, 0.5, 0.75].map(function (p) {
        return Math.max(0, Math.min(total - segLen, Math.round(total * p - segLen / 2)));
      });
    }

    var chData = [];
    for (var c = 0; c < chs; c++) chData.push(audioBuffer.getChannelData(c));

    var tot = { act: 0, db: 0, cent: 0, flux: 0, onsets: 0, secs: 0 };
    var acfSum = null, minLag = 0, maxLag = 0, frameRate = 0, segs = 0;

    for (var si = 0; si < starts.length; si++) {
      var x = new Float32Array(segLen);
      for (var ch = 0; ch < chs; ch++) {
        var d = chData[ch], st = starts[si];
        for (var i = 0; i < segLen; i++) x[i] += d[st + i] / chs;
      }
      var seg = analyzeSegment(x, sr);
      await tick(); // keep the UI responsive
      if (!seg) continue;
      segs++;
      tot.act += seg.activeFrames; tot.db += seg.dbSum; tot.cent += seg.centSum;
      tot.flux += seg.fluxSum; tot.onsets += seg.onsets; tot.secs += seg.seconds;
      if (!acfSum) {
        acfSum = new Float32Array(seg.acf.length);
        minLag = seg.minLag; maxLag = seg.maxLag; frameRate = seg.frameRate;
      }
      for (var k = 0; k < seg.acf.length && k < acfSum.length; k++) acfSum[k] += seg.acf[k];
    }
    if (!segs || tot.act === 0) return null;

    for (var q = 0; q < acfSum.length; q++) acfSum[q] /= segs;
    var tempo = pickTempo(acfSum, minLag, maxLag, frameRate);

    return {
      ver: VERSION,
      loud: tot.db / tot.act,
      bright: tot.cent / tot.act,
      punch: tot.flux / tot.act,
      dens: tot.onsets / tot.secs,
      bpm: tempo.bpm,
      pulse: tempo.pulse
    };
  }

  // ---------- scoring ----------
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

  function foldBpm(b) {
    while (b < 70) b *= 2;
    while (b > 180) b /= 2;
    return b;
  }

  function normalize(f) {
    var raw = [f.loud, f.bright, f.punch, f.dens, f.bpm == null ? null : foldBpm(f.bpm)];
    return raw.map(function (v, i) {
      if (v == null || isNaN(v)) return 0.5;
      return sigmoid((v - SHAPE[i].mid) / SHAPE[i].s);
    });
  }

  function dot(w, n) {
    var s = 0;
    for (var i = 0; i < w.length; i++) s += w[i] * n[i];
    return s * 100;
  }

  function scoreOf(f, calib) {
    return dot((calib || defaultCalib()).w, normalize(f));
  }

  function bandOf(score, t1, t2) { return score < t1 ? 0 : score < t2 ? 1 : 2; }

  function classify(f, calib) {
    var c = calib || defaultCalib();
    return bandOf(scoreOf(f, c), c.t1, c.t2);
  }

  function describe(f, calib) {
    var c = calib || defaultCalib();
    var n = normalize(f);
    return {
      score: dot(c.w, n),
      parts: FEATURE_NAMES.map(function (name, i) {
        return { name: name, value: Math.round(n[i] * 100), weight: c.w[i] };
      }),
      raw: { loudDb: f.loud, brightHz: f.bright, punch: f.punch, onsetsPerSec: f.dens, bpm: f.bpm }
    };
  }

  // ---------- learning from "Fix this song" ----------
  // samples: [{ feat, label }]  label 0 chill / 1 mid / 2 high.
  // Tunes the 5 weights and the two thresholds to minimise ordinal mistakes on the
  // user's corrections, with a pull toward the defaults so a few corrections can't
  // wreck everything.
  function calibrate(samples, prior) {
    var base = prior || defaultCalib();
    var data = samples.filter(function (s) { return s.feat; });
    if (data.length < 6) return base;
    var distinct = {};
    data.forEach(function (s) { distinct[s.label] = 1; });
    if (Object.keys(distinct).length < 2) return base;

    var norms = data.map(function (s) { return normalize(s.feat); });
    var labels = data.map(function (s) { return s.label; });
    var n = data.length;

    function fitThresholds(w) {
      var sc = norms.map(function (v) { return dot(w, v); });
      var best = { cost: 1e9, t1: DEFAULT_T1, t2: DEFAULT_T2 };
      for (var t1 = 15; t1 <= 70; t1 += 2) {
        for (var t2 = t1 + 6; t2 <= 90; t2 += 2) {
          var err = 0;
          for (var i = 0; i < n; i++) err += Math.abs(bandOf(sc[i], t1, t2) - labels[i]);
          var cost = err / n + 0.0003 * ((t1 - DEFAULT_T1) * (t1 - DEFAULT_T1) + (t2 - DEFAULT_T2) * (t2 - DEFAULT_T2));
          if (cost < best.cost) best = { cost: cost, t1: t1, t2: t2 };
        }
      }
      return best;
    }

    function objective(w) {
      var th = fitThresholds(w);
      var reg = 0;
      for (var i = 0; i < w.length; i++) reg += (w[i] - DEFAULT_W[i]) * (w[i] - DEFAULT_W[i]);
      return { obj: th.cost + 1.5 * reg, t1: th.t1, t2: th.t2 };
    }

    function renorm(w) {
      var s = 0, i;
      for (i = 0; i < w.length; i++) { if (w[i] < 0.03) w[i] = 0.03; s += w[i]; }
      for (i = 0; i < w.length; i++) w[i] /= s;
      return w;
    }

    var w = DEFAULT_W.slice();
    var cur = objective(w);
    for (var round = 0; round < 12; round++) {
      var improved = false;
      for (var i = 0; i < w.length; i++) {
        [0.7, 1.4].forEach(function (mult) {
          var cand = w.slice();
          cand[i] *= mult;
          renorm(cand);
          var r = objective(cand);
          if (r.obj < cur.obj - 1e-9) { w = cand; cur = r; improved = true; }
        });
      }
      if (!improved) break;
    }
    return { w: w, t1: cur.t1, t2: cur.t2, n: n };
  }

  global.VibeClassifier = {
    VERSION: VERSION,
    FEATURE_NAMES: FEATURE_NAMES,
    analyze: analyze,
    normalize: normalize,
    scoreOf: scoreOf,
    classify: classify,
    describe: describe,
    calibrate: calibrate,
    defaultCalib: defaultCalib
  };
})(typeof self !== 'undefined' ? self : globalThis);
