import QtQuick
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui

BarWidget {
  id: root
  moduleName: "cyberzensec.sentinel"
  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  readonly property string sentinelBin: "hex-sentinel"
  readonly property int maxStatusLineLen: 32768
  readonly property int maxRecentCards: 5
  readonly property int maxFrozenPids: 64
  readonly property color secondaryText: Util.alpha(Commons.Color.popups.text, 0.65)

  // Core daemon telemetry (from status-stream JSON)
  property string shieldState: "idle"
  property int eventsTotal: 0
  property int alertsTotal: 0
  property int warnsTotal: 0
  property real avgNpuMs: 0
  property real dutyPct: 0
  property string sensorMode: "proc+ss"
  property int ebpfEvents: 0
  property int dnsEvents: 0
  property int baselineSamples: 0
  property int feedbackSamples: 0
  property real aeP99Mse: 0

  // Extended telemetry (graceful defaults when absent)
  property bool guardMode: false
  property bool autoClip: false
  property int autoClipSanitized: 0
  property int chainsTotal: 0
  property var frozenPids: []
  property bool auditOk: true
  property int intelIocs: 0
  property bool sensorAlive: true
  property bool semanticModel: false
  property int distillSamples: 0
  property int activeSuppressions: 0
  property bool apiActive: false
  property int apiRequests: 0
  property var recentIncidents: []

  // UI & preview state
  property bool popupOpen: false
  property bool streamEnabled: true
  readonly property alias popupContent: column

  // Interactive async action states
  property bool guardPending: false
  property bool autoClipPending: false
  property bool retrainPending: false
  property bool clipPending: false
  property int investigateRunningId: 0
  property int triageRunningId: 0
  property var triageCache: ({})
  property var collapsedTriageIds: ({})
  property var feedbackStateById: ({})
  property var feedbackQueue: []
  property int feedbackActiveId: 0
  property var freezeQueue: []
  property int freezeActivePid: 0
  property bool freezeActiveTarget: false
  property var localFrozenOverrides: ({})

  // Transient status banner (i18n-backed so language switches re-render live)
  property string bannerKey: ""
  property var bannerArgs: []
  property int bannerCount: -1
  property bool bannerError: false

  // Internal dedup / debounce state
  property string _lastRecentSig: ""
  property double _guardOverrideUntil: 0
  property double _autoClipOverrideUntil: 0
  property string _triageStdoutBuf: ""
  property string _clipStdoutBuf: ""
  property string _freezeStdoutBuf: ""

  function close() { popupOpen = false }

  component PlainText: Text {
    textFormat: Text.PlainText
    font.family: Style.font.family
  }

  // ---- Input validation & sanitization ----

  function safeInt(v) {
    var n = Math.floor(Number(v))
    return isFinite(n) && n >= 0 && n <= 2147483647 ? n : 0
  }

  function safePositiveInt(v) {
    var n = Math.floor(Number(v))
    return isFinite(n) && n >= 1 && n <= 2147483647 ? n : 0
  }

  function safeReal(v, lo, hi) {
    var n = Number(v)
    if (!isFinite(n)) return lo
    return Math.min(hi, Math.max(lo, n))
  }

  function cleanSingleLine(v, maxLen) {
    var s = String(v === undefined || v === null ? "" : v)
    s = s.replace(/[\x00-\x1F\x7F]/g, " ").replace(/\s+/g, " ").trim()
    return s.length > maxLen ? s.slice(0, maxLen) : s
  }

  function cleanMultiline(v, maxLen) {
    var s = String(v === undefined || v === null ? "" : v)
    s = s.replace(/\r\n?/g, "\n").replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, "").trim()
    return s.length > maxLen ? s.slice(0, maxLen) : s
  }

  function neutralizeMarkup(v) {
    return cleanSingleLine(v, 300).replace(/[<>&]/g, " ")
  }

  function extractPidFromSubject(subject) {
    var m = String(subject || "").match(/\bpid=(\d{1,10})\b/)
    return m ? safePositiveInt(m[1]) : 0
  }

  function extractLastJsonObject(raw) {
    var text = String(raw || "").trim()
    if (!text || text.length > 65536) return null
    try {
      var direct = JSON.parse(text)
      if (direct && typeof direct === "object") return direct
    } catch (e) {
      // Fallback: find the last JSON object block in mixed stdout
    }
    var lastEnd = text.lastIndexOf("}")
    if (lastEnd < 0) return null
    var searchFrom = text.lastIndexOf("{", lastEnd)
    var attempts = 0
    while (searchFrom >= 0 && attempts < 16) {
      attempts++
      try {
        var parsed = JSON.parse(text.slice(searchFrom, lastEnd + 1))
        if (parsed && typeof parsed === "object") return parsed
      } catch (e2) {
        // Keep scanning backward for outer opening brace
      }
      searchFrom = text.lastIndexOf("{", searchFrom - 1)
    }
    return null
  }

  function cloneMap(obj) {
    var out = {}
    if (obj) {
      for (var k in obj) out[k] = obj[k]
    }
    return out
  }

  function showBanner(key, args, isError, pluralCount) {
    root.bannerKey = String(key || "")
    root.bannerArgs = Array.isArray(args) ? args : []
    root.bannerError = !!isError
    root.bannerCount = (pluralCount !== undefined && pluralCount !== null) ? Number(pluralCount) : -1
    if (root.bannerKey.length > 0) bannerTimer.restart()
    else bannerTimer.stop()
  }

  function formatBannerText() {
    if (!root.bannerKey) return ""
    var txt = root.bannerCount >= 0
      ? strings.tn(root.bannerKey, root.bannerCount)
      : strings.t(root.bannerKey)
    for (var i = 0; i < root.bannerArgs.length; i++) {
      txt = txt.arg(String(root.bannerArgs[i]))
    }
    return txt
  }

  // ---- Telemetry parsing ----

  function sanitizeIncident(raw) {
    if (!raw || typeof raw !== "object") return null
    var sev = String(raw.severity || "warn").toLowerCase()
    if (sev !== "alert" && sev !== "warn" && sev !== "clean") sev = "warn"
    var eng = cleanSingleLine(raw.engine || "unknown", 24).toLowerCase()
    var subj = cleanSingleLine(raw.subject || "", 120)
    var pidVal = raw.pid !== undefined && raw.pid !== null
      ? safePositiveInt(raw.pid)
      : extractPidFromSubject(subj)
    return {
      id: safeInt(raw.id),
      ts: safeReal(raw.ts, 0, 4102444800),
      engine: eng,
      severity: sev,
      score: safeReal(raw.score, 0, 1.0),
      subject: subj,
      evidence: cleanSingleLine(raw.evidence || "", 240),
      action: cleanSingleLine(raw.action || "", 32),
      anomaly_ratio: safeReal(raw.anomaly_ratio, 0, 999),
      pid: pidVal,
      triage: cleanMultiline(raw.triage || "", 1200)
    }
  }

  function applyStatusLine(line) {
    if (!line || line.length > root.maxStatusLineLen) return
    try {
      var obj = JSON.parse(line)
      if (!obj || typeof obj !== "object") return

      var st = String(obj.state || "idle")
      if (st === "clean" || st === "warn" || st === "alert" || st === "idle") {
        root.shieldState = st
      }
      root.eventsTotal = safeInt(obj.events_total)
      root.alertsTotal = safeInt(obj.alerts_total)
      root.warnsTotal = safeInt(obj.warns_total)
      root.avgNpuMs = safeReal(obj.avg_npu_ms, 0, 1000)
      root.dutyPct = safeReal(obj.duty_pct, 0, 100)
      var sm = String(obj.sensor_mode || "proc+ss")
      root.sensorMode = (sm === "ebpf+dns") ? "ebpf+dns" : "proc+ss"
      root.ebpfEvents = safeInt(obj.ebpf_events)
      root.dnsEvents = safeInt(obj.dns_events)
      root.baselineSamples = safeInt(obj.baseline_samples)
      root.feedbackSamples = safeInt(obj.feedback_samples)
      root.aeP99Mse = safeReal(obj.ae_p99_mse, 0, 100)

      // Extended fields — gracefully tolerate missing keys from older daemons
      var nowMs = Date.now()
      if (!root.guardPending && nowMs >= root._guardOverrideUntil) {
        if (obj.guard_mode !== undefined) root.guardMode = !!obj.guard_mode
        else if (obj.contain !== undefined) root.guardMode = !!obj.contain
      }
      if (!root.autoClipPending && nowMs >= root._autoClipOverrideUntil) {
        if (obj.auto_clip !== undefined) root.autoClip = !!obj.auto_clip
      }
      root.autoClipSanitized = obj.auto_clip_sanitized !== undefined ? safeInt(obj.auto_clip_sanitized) : 0
      root.chainsTotal = obj.chains_total !== undefined ? safeInt(obj.chains_total) : 0
      root.auditOk = obj.audit_ok === undefined ? true : !!obj.audit_ok
      root.intelIocs = obj.intel_iocs !== undefined ? safeInt(obj.intel_iocs) : 0
      root.sensorAlive = obj.sensor_alive === undefined ? true : !!obj.sensor_alive
      root.semanticModel = obj.semantic_model !== undefined ? !!obj.semantic_model : false
      root.distillSamples = obj.distill_samples !== undefined ? safeInt(obj.distill_samples) : 0
      root.activeSuppressions = obj.active_suppressions !== undefined ? safeInt(obj.active_suppressions) : 0
      root.apiActive = !!(obj.api_sock && String(obj.api_sock).length > 0)
      root.apiRequests = obj.api_requests !== undefined ? safeInt(obj.api_requests) : 0

      var parsedFrozen = []
      if (Array.isArray(obj.frozen_pids)) {
        var fLim = Math.min(obj.frozen_pids.length, root.maxFrozenPids)
        for (var fi = 0; fi < fLim; fi++) {
          var fp = safePositiveInt(obj.frozen_pids[fi])
          if (fp > 1 && parsedFrozen.indexOf(fp) < 0) parsedFrozen.push(fp)
        }
      }
      root.frozenPids = parsedFrozen

      // Expire settled local freeze overrides once server truth catches up or TTL lapses
      var nextOv = {}
      var ovChanged = false
      for (var pk in root.localFrozenOverrides) {
        var entry = root.localFrozenOverrides[pk]
        if (entry && nowMs < entry.until) nextOv[pk] = entry
        else ovChanged = true
      }
      if (ovChanged) root.localFrozenOverrides = nextOv

      var items = []
      if (Array.isArray(obj.recent)) {
        var lim = Math.min(obj.recent.length, root.maxRecentCards)
        for (var i = 0; i < lim; i++) {
          var inc = sanitizeIncident(obj.recent[i])
          if (inc) items.push(inc)
        }
      }
      var sig = JSON.stringify(items)
      if (sig !== root._lastRecentSig) {
        root._lastRecentSig = sig
        root.recentIncidents = items
      }
    } catch (e) {
      // Ignore malformed JSON lines
    }
  }

  // ---- Display helpers (all i18n-driven) ----

  function stateLabel() {
    if (root.shieldState === "alert") return strings.t("state.alert")
    if (root.shieldState === "warn") return strings.t("state.warn")
    if (root.shieldState === "clean") return strings.t("state.clean")
    return strings.t("state.idle")
  }

  function stateColor() {
    if (root.shieldState === "alert" || !root.auditOk) return Commons.Color.urgent
    if (root.shieldState === "warn") return Commons.Color.warning
    if (root.shieldState === "clean") return root.guardMode ? Commons.Color.accent : Commons.Color.popups.text
    return Commons.Color.muted
  }

  function shieldGlyph() {
    if (root.shieldState === "alert" || !root.auditOk) return "\u{F0ECC}"
    if (root.shieldState === "warn") return "\u{F0ECD}"
    if (root.shieldState === "idle") return "\u{F099C}"
    return root.guardMode ? "\u{F099D}" : "\u{F0565}"
  }

  function sensorShortLabel() {
    return root.sensorMode === "ebpf+dns"
      ? strings.t("telemetry.sensorEbpf")
      : strings.t("telemetry.sensorProc")
  }

  function sensorStatusLabel() {
    if (root.sensorMode === "proc+ss") return strings.t("telemetry.sensorFallback")
    return root.sensorAlive
      ? strings.t("telemetry.sensorLive")
      : strings.t("telemetry.sensorOffline")
  }

  function sensorHealthy() {
    return root.sensorMode === "ebpf+dns" && root.sensorAlive
  }

  function sensorDegraded() {
    return root.sensorMode === "ebpf+dns" && !root.sensorAlive
  }

  function severityLabel(sev) {
    if (sev === "alert") return strings.t("severity.alert")
    if (sev === "warn") return strings.t("severity.warn")
    return strings.t("severity.clean")
  }

  function severityColor(sev) {
    if (sev === "alert") return Commons.Color.urgent
    if (sev === "warn") return Commons.Color.warning
    return Commons.Color.muted
  }

  function engineLabel(eng) {
    var k = String(eng || "").toLowerCase()
    if (k === "proc") return strings.t("engine.proc")
    if (k === "net") return strings.t("engine.net")
    if (k === "chain") return strings.t("engine.chain")
    if (k === "clip") return strings.t("engine.clip")
    if (k === "bin") return strings.t("engine.bin")
    if (k === "behavior") return strings.t("engine.behavior")
    if (k === "watchdog") return strings.t("engine.watchdog")
    return strings.t("engine.unknown")
  }

  function formatShortTime(tsSec) {
    var t = Number(tsSec)
    if (!isFinite(t) || t <= 0) return ""
    try {
      var d = new Date(t * 1000)
      return d.toLocaleTimeString(Qt.locale(Commons.I18n.formatLocale), "HH:mm")
    } catch (e) {
      return ""
    }
  }

  function shortModelName(model) {
    var s = cleanSingleLine(model || "", 64)
    if (!s) return ""
    return s.replace(/\.gguf$/i, "").replace(/-Q\d+_[0-9A-Za-z_]+$/i, "")
  }

  function isPidFrozen(pid, action) {
    var p = safePositiveInt(pid)
    if (p <= 1) return false
    var ov = root.localFrozenOverrides[String(p)]
    if (ov && Date.now() < ov.until) return !!ov.frozen
    if (Array.isArray(root.frozenPids) && root.frozenPids.indexOf(p) >= 0) return true
    return String(action || "") === "SIGSTOP_frozen"
  }

  function triageEntryFor(inc) {
    if (!inc) return null
    var key = String(safeInt(inc.id))
    if (key !== "0" && root.triageCache[key]) return root.triageCache[key]
    if (inc.triage && String(inc.triage).length > 0) {
      return { analysis: String(inc.triage), model: "", wallMs: 0 }
    }
    return null
  }

  function isTriageExpanded(inc) {
    var entry = triageEntryFor(inc)
    if (!entry || !entry.analysis) return false
    return !root.collapsedTriageIds[String(safeInt(inc.id))]
  }

  function toggleTriageCollapsed(id) {
    var safeId = safePositiveInt(id)
    if (safeId <= 0) return
    var key = String(safeId)
    var next = cloneMap(root.collapsedTriageIds)
    next[key] = !next[key]
    root.collapsedTriageIds = next
  }

  function incidentsSummaryText() {
    var aText = strings.tn("incidents.alerts", root.alertsTotal).arg(Commons.I18n.formatNumber(root.alertsTotal, 0))
    var wText = strings.tn("incidents.warns", root.warnsTotal).arg(Commons.I18n.formatNumber(root.warnsTotal, 0))
    var fCount = Array.isArray(root.frozenPids) ? root.frozenPids.length : 0
    if (fCount > 0) {
      var fText = strings.tn("incidents.frozenCount", fCount).arg(Commons.I18n.formatNumber(fCount, 0))
      return strings.t("incidents.summaryFrozen").arg(aText).arg(wText).arg(fText)
    }
    return strings.t("incidents.summary").arg(aText).arg(wText)
  }

  function buildTooltip() {
    var tpl = strings.t("tooltip")
    if (tpl.indexOf("%1") < 0) return strings.t("title")
    return tpl
      .arg(root.stateLabel())
      .arg(root.guardMode ? strings.t("guard.on") : strings.t("guard.observe"))
      .arg(root.sensorShortLabel())
      .arg(Commons.I18n.formatNumber(root.eventsTotal, 0))
      .arg(Commons.I18n.formatNumber(root.alertsTotal, 0))
      .arg(Commons.I18n.formatNumber(root.avgNpuMs, 2))
  }

  // ---- Interactive CLI actions (strict argv arrays, never shell-interpolated) ----

  function toggleGuardMode() {
    if (root.guardPending || guardProc.running) return
    var targetOn = !root.guardMode
    root.guardPending = true
    guardProc.targetOn = targetOn
    guardProc.command = [root.sentinelBin, "guard", targetOn ? "on" : "off"]
    guardProc.running = true
  }

  function markIncidentBenign(id) {
    var safeId = safePositiveInt(id)
    if (safeId <= 0) return
    var key = String(safeId)
    var st = root.feedbackStateById[key]
    if (st === "saving" || st === "done") return

    var nextMap = cloneMap(root.feedbackStateById)
    nextMap[key] = "saving"
    root.feedbackStateById = nextMap

    var q = root.feedbackQueue.slice()
    q.push(safeId)
    root.feedbackQueue = q
    pumpFeedbackQueue()
  }

  function pumpFeedbackQueue() {
    if (feedbackProc.running || root.feedbackQueue.length === 0) return
    var q = root.feedbackQueue.slice()
    var nextId = safePositiveInt(q.shift())
    root.feedbackQueue = q
    if (nextId <= 0) return
    root.feedbackActiveId = nextId
    feedbackProc.command = [root.sentinelBin, "feedback", String(nextId), "benign", "--retrain"]
    feedbackProc.running = true
  }

  function requestAiTriage(id) {
    var safeId = safePositiveInt(id)
    if (safeId <= 0) return
    if (triageProc.running) return
    root.triageRunningId = safeId
    root._triageStdoutBuf = ""
    // Ensure card will show result once ready
    var nextCol = cloneMap(root.collapsedTriageIds)
    delete nextCol[String(safeId)]
    root.collapsedTriageIds = nextCol
    triageProc.command = [root.sentinelBin, "triage-id", String(safeId)]
    triageProc.running = true
  }

  function toggleFreezePid(pid, currentlyFrozen) {
    var safePid = safePositiveInt(pid)
    if (safePid <= 1) return
    var wantFreeze = !currentlyFrozen
    var q = root.freezeQueue.slice()
    q.push({ pid: safePid, freeze: wantFreeze })
    root.freezeQueue = q
    pumpFreezeQueue()
  }

  function pumpFreezeQueue() {
    if (freezeProc.running || root.freezeQueue.length === 0) return
    var q = root.freezeQueue.slice()
    var job = q.shift()
    root.freezeQueue = q
    if (!job || safePositiveInt(job.pid) <= 1) return
    root.freezeActivePid = safePositiveInt(job.pid)
    root.freezeActiveTarget = !!job.freeze
    root._freezeStdoutBuf = ""
    freezeProc.command = [
      root.sentinelBin,
      root.freezeActiveTarget ? "freeze" : "unfreeze",
      String(root.freezeActivePid)
    ]
    freezeProc.running = true
  }

  function sanitizeClipboard() {
    if (root.clipPending || clipProc.running) return
    root.clipPending = true
    root._clipStdoutBuf = ""
    clipProc.command = [root.sentinelBin, "sanitize-clip"]
    clipProc.running = true
  }

  function toggleAutoClip() {
    if (root.autoClipPending || autoClipProc.running) return
    var targetOn = !root.autoClip
    root.autoClipPending = true
    autoClipProc.targetOn = targetOn
    autoClipProc.command = [root.sentinelBin, "auto-clip", targetOn ? "on" : "off"]
    autoClipProc.running = true
  }

  function triggerRetrain() {
    if (root.retrainPending || retrainProc.running) return
    root.retrainPending = true
    retrainProc.command = [root.sentinelBin, "retrain", "--only", "all"]
    retrainProc.running = true
  }

  function investigateIncident(id) {
    var safeId = safePositiveInt(id)
    if (safeId <= 0) return
    root.close()
    Util.execArgv([root.sentinelBin, "investigate", String(safeId)])
  }

  function openBaselineTerminal() {
    root.close()
    if (root.bar) {
      root.bar.run("omarchy-launch-floating-terminal-with-presentation hex-sentinel baseline")
    } else {
      Util.execArgv(["omarchy-launch-floating-terminal-with-presentation", root.sentinelBin, "baseline"])
    }
  }

  function openIncidentsTerminal() {
    root.close()
    if (root.bar) {
      root.bar.run("omarchy-launch-floating-terminal-with-presentation hex-sentinel incidents --limit 25")
    } else {
      Util.execArgv(["omarchy-launch-floating-terminal-with-presentation", root.sentinelBin, "incidents", "--limit", "25"])
    }
  }

  // ---- Services & processes ----

  Commons.Translations { id: strings; directory: Qt.resolvedUrl("i18n") }

  Process {
    id: statusProc
    command: [root.sentinelBin, "status-stream", "--interval", "2.0"]
    running: root.streamEnabled
    stdout: SplitParser {
      onRead: function(line) {
        if (root.streamEnabled) root.applyStatusLine(line)
      }
    }
    onExited: {
      if (root.streamEnabled) restartTimer.restart()
    }
  }

  Timer {
    id: restartTimer
    interval: 5000
    repeat: false
    onTriggered: {
      if (root.streamEnabled) statusProc.running = true
    }
  }

  Timer {
    id: bannerTimer
    interval: 4500
    repeat: false
    onTriggered: {
      root.bannerKey = ""
      root.bannerArgs = []
      root.bannerCount = -1
      root.bannerError = false
    }
  }

  Process {
    id: guardProc
    property bool targetOn: false
    running: false
    onExited: function(exitCode) {
      root.guardPending = false
      if (exitCode === 0) {
        root.guardMode = guardProc.targetOn
        root._guardOverrideUntil = Date.now() + 5000
        root.showBanner(guardProc.targetOn ? "banner.guardOn" : "banner.guardOff", [], false)
      } else {
        root.showBanner("banner.guardError", [], true)
      }
    }
  }

  Process {
    id: feedbackProc
    running: false
    onExited: function(exitCode) {
      var doneId = root.feedbackActiveId
      root.feedbackActiveId = 0
      if (doneId > 0) {
        var nextMap = cloneMap(root.feedbackStateById)
        nextMap[String(doneId)] = (exitCode === 0) ? "done" : "error"
        root.feedbackStateById = nextMap
        var idStr = Commons.I18n.formatNumber(doneId, 0)
        if (exitCode === 0) root.showBanner("banner.benignDone", [idStr], false)
        else root.showBanner("banner.benignError", [idStr], true)
      }
      root.pumpFeedbackQueue()
    }
  }

  Process {
    id: triageProc
    running: false
    stdout: StdioCollector {
      id: triageStdout
      waitForEnd: true
      onStreamFinished: {
        root._triageStdoutBuf = String(text || "")
        if (!triageProc.running && root.triageRunningId > 0) {
          root.finalizeTriage(0)
        }
      }
    }
    onExited: function(exitCode) {
      if (exitCode !== 0 || root._triageStdoutBuf.length > 0 || String(triageStdout.text || "").length > 0) {
        root.finalizeTriage(exitCode)
      } else {
        // Allow stdout collector flush if pipe finishes right after exit
        triageFinalizeTimer.exitCode = exitCode
        triageFinalizeTimer.restart()
      }
    }
  }

  Timer {
    id: triageFinalizeTimer
    property int exitCode: 0
    interval: 60
    repeat: false
    onTriggered: root.finalizeTriage(exitCode)
  }

  function finalizeTriage(exitCode) {
    var activeId = root.triageRunningId
    if (activeId <= 0) return
    triageFinalizeTimer.stop()
    var raw = root._triageStdoutBuf.length > 0 ? root._triageStdoutBuf : String(triageStdout.text || "")
    root.triageRunningId = 0
    root._triageStdoutBuf = ""

    var parsed = extractLastJsonObject(raw)
    if (exitCode === 0 && parsed && typeof parsed.analysis === "string" && parsed.analysis.trim().length > 0) {
      var nextCache = cloneMap(root.triageCache)
      nextCache[String(activeId)] = {
        analysis: cleanMultiline(parsed.analysis, 1200),
        model: shortModelName(parsed.model || ""),
        wallMs: safeReal(parsed.wall_ms, 0, 600000)
      }
      root.triageCache = nextCache
    } else {
      root.showBanner("triage.error", [], true)
    }
  }

  Process {
    id: freezeProc
    running: false
    stdout: StdioCollector {
      id: freezeStdout
      waitForEnd: true
      onStreamFinished: root._freezeStdoutBuf = String(text || "")
    }
    onExited: function(exitCode) {
      var pid = root.freezeActivePid
      var wantFreeze = root.freezeActiveTarget
      var raw = root._freezeStdoutBuf.length > 0 ? root._freezeStdoutBuf : String(freezeStdout.text || "")
      root.freezeActivePid = 0
      root._freezeStdoutBuf = ""

      if (pid > 1) {
        var parsed = extractLastJsonObject(raw)
        var pidStr = String(pid)
        var ok = (exitCode === 0) && (!parsed || parsed.ok !== false)
        if (ok) {
          var nextOv = cloneMap(root.localFrozenOverrides)
          nextOv[pidStr] = { frozen: wantFreeze, until: Date.now() + 5000 }
          root.localFrozenOverrides = nextOv
          root.showBanner(wantFreeze ? "banner.frozen" : "banner.unfrozen", [pidStr], false)
        } else {
          var reason = parsed && parsed.reason ? String(parsed.reason).toLowerCase() : ""
          if (reason.indexOf("protect") >= 0) {
            root.showBanner("banner.freezeProtected", [pidStr], true)
          } else {
            root.showBanner("banner.freezeError", [pidStr], true)
          }
        }
      }
      root.pumpFreezeQueue()
    }
  }

  Process {
    id: clipProc
    running: false
    stdout: StdioCollector {
      id: clipStdout
      waitForEnd: true
      onStreamFinished: root._clipStdoutBuf = String(text || "")
    }
    onExited: function(exitCode) {
      var raw = root._clipStdoutBuf.length > 0 ? root._clipStdoutBuf : String(clipStdout.text || "")
      root.clipPending = false
      root._clipStdoutBuf = ""
      if (exitCode !== 0) {
        root.showBanner("banner.clipError", [], true)
        return
      }
      var parsed = extractLastJsonObject(raw)
      var removedCount = 0
      if (parsed) {
        if (Array.isArray(parsed.removed)) removedCount = parsed.removed.length
        else if (Array.isArray(parsed.tags)) removedCount = parsed.tags.length
        else if (Array.isArray(parsed.threats)) removedCount = parsed.threats.length
        else if (parsed.removed_count !== undefined) removedCount = safeInt(parsed.removed_count)
        else if (parsed.changed === true || parsed.sanitized === true) removedCount = 1
      }
      if (removedCount > 0) {
        root.showBanner("banner.clipSanitized", [Commons.I18n.formatNumber(removedCount, 0)], false, removedCount)
      } else {
        root.showBanner("banner.clipClean", [], false)
      }
    }
  }

  Process {
    id: autoClipProc
    property bool targetOn: false
    running: false
    onExited: function(exitCode) {
      root.autoClipPending = false
      if (exitCode === 0) {
        root.autoClip = autoClipProc.targetOn
        root._autoClipOverrideUntil = Date.now() + 5000
        root.showBanner(autoClipProc.targetOn ? "banner.autoClipOn" : "banner.autoClipOff", [], false)
      } else {
        root.showBanner("banner.autoClipError", [], true)
      }
    }
  }

  Process {
    id: retrainProc
    running: false
    onExited: function(exitCode) {
      root.retrainPending = false
      if (exitCode === 0) {
        root.showBanner("banner.retrainDone", [], false)
      } else {
        root.showBanner("banner.retrainError", [], true)
      }
    }
  }

  Process {
    id: investigateProc
    property int targetId: 0
    running: false
    onExited: function(exitCode) {
      var doneId = investigateProc.targetId
      investigateProc.targetId = 0
      root.investigateRunningId = 0
      if (exitCode !== 0 && doneId > 0) {
        root.showBanner("banner.investigateError", [Commons.I18n.formatNumber(doneId, 0)], true)
      }
    }
  }

  // ---- Bar Widget Button ----

  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    text: root.alertsTotal > 0
      ? root.shieldGlyph() + " " + Commons.I18n.formatNumber(root.alertsTotal, 0)
      : root.shieldGlyph()
    active: root.shieldState === "alert" || root.shieldState === "warn" || !root.auditOk
    activeColor: (root.shieldState === "alert" || !root.auditOk)
      ? (root.bar ? root.bar.urgent : Commons.Color.urgent)
      : Commons.Color.warning
    dimmed: root.shieldState === "idle"
    tooltipText: root.neutralizeMarkup(root.buildTooltip())
    onPressed: function(mouseButton) {
      if (mouseButton === Qt.RightButton) {
        root.openBaselineTerminal()
      } else {
        root.popupOpen = !root.popupOpen
      }
    }

    // Subtle accent indicator dot when Guard Mode is actively armed
    Rectangle {
      id: guardDot
      width: Style.space(4)
      height: Style.space(4)
      radius: width / 2
      anchors.right: parent.right
      anchors.bottom: parent.bottom
      anchors.rightMargin: Style.space(2)
      anchors.bottomMargin: Style.space(3)
      color: Commons.Color.accent
      opacity: root.guardMode && root.shieldState !== "idle" ? 1 : 0
      visible: opacity > 0

      Behavior on opacity {
        NumberAnimation { duration: Style.duration(160); easing.type: Easing.OutCubic }
      }
    }
  }

  // ---- Interactive SOC PopupCard ----

  PopupCard {
    id: popup
    anchorItem: root
    bar: root.bar
    owner: root
    open: root.popupOpen
    contentWidth: popup.fittedContentWidth(Style.space(392))
    contentHeight: popup.fittedContentHeight(column.implicitHeight)

    Column {
      id: column
      width: parent.width
      spacing: Style.space(10)

      // 1. Header row: Title + Status subtitle + Guard Mode toggle pill
      Item {
        id: headerRow
        width: parent.width
        implicitHeight: Math.max(headerLeft.implicitHeight, guardPill.implicitHeight)
        height: implicitHeight

        Row {
          id: headerLeft
          anchors.left: parent.left
          anchors.right: guardPill.left
          anchors.rightMargin: Style.space(8)
          anchors.verticalCenter: parent.verticalCenter
          spacing: Style.space(8)

          PlainText {
            id: headerIcon
            text: root.shieldGlyph()
            color: root.stateColor()
            font.pixelSize: Style.font.iconLarge
            anchors.verticalCenter: parent.verticalCenter
          }

          Column {
            width: Math.max(0, headerLeft.width - headerIcon.implicitWidth - headerLeft.spacing)
            spacing: Style.space(1)
            anchors.verticalCenter: parent.verticalCenter

            PlainText {
              width: parent.width
              text: strings.t("title")
              color: Commons.Color.popups.text
              font.pixelSize: Style.font.title
              font.bold: true
              elide: Text.ElideRight
            }

            Row {
              width: parent.width
              spacing: Style.space(5)

              Rectangle {
                width: Style.space(6)
                height: Style.space(6)
                radius: width / 2
                anchors.verticalCenter: parent.verticalCenter
                color: root.stateColor()
              }

              PlainText {
                width: Math.max(0, parent.width - Style.space(11))
                text: root.stateLabel()
                color: (root.shieldState === "alert" || root.shieldState === "warn" || !root.auditOk)
                  ? root.stateColor()
                  : root.secondaryText
                font.pixelSize: Style.font.bodySmall
                elide: Text.ElideRight
              }
            }
          }
        }

        Button {
          id: guardPill
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
          bordered: true
          selected: root.guardMode
          foreground: Commons.Color.popups.text
          accent: Commons.Color.accent
          iconText: root.guardPending ? "\u{F0450}" : (root.guardMode ? "\u{F099D}" : "\u{F0565}")
          iconSpinning: root.guardPending
          text: root.guardPending
            ? strings.t("guard.updating")
            : (root.guardMode ? strings.t("guard.on") : strings.t("guard.observe"))
          fontSize: Style.font.bodySmall
          iconSize: Style.font.iconSmall
          horizontalPadding: Style.space(9)
          verticalPadding: Style.space(5)
          tooltipText: strings.t("guard.tooltip")
          enabled: !root.guardPending
          opacity: enabled ? 1.0 : 0.7
          onClicked: root.toggleGuardMode()
        }
      }

      PanelSeparator { foreground: Commons.Color.popups.text }

      // 2. Compact 2x3 telemetry grid
      Grid {
        id: telemetryGrid
        columns: 2
        columnSpacing: Style.space(6)
        rowSpacing: Style.space(6)
        width: parent.width

        readonly property real cellWidth: Math.floor((width - columnSpacing) / 2)
        readonly property int tileRadius: Math.min(Style.cornerRadius, Style.space(6))

        // Tile 1: Sensor + alive indicator
        Rectangle {
          width: telemetryGrid.cellWidth
          height: sensorCol.implicitHeight + Style.space(10)
          radius: telemetryGrid.tileRadius
          color: Style.normalFillFor(Commons.Color.popups.text, Commons.Color.accent)
          border.width: 1
          border.color: root.sensorDegraded()
            ? Util.alpha(Commons.Color.urgent, 0.45)
            : Util.alpha(Commons.Color.popups.text, 0.10)

          Column {
            id: sensorCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: Style.space(8)
            anchors.rightMargin: Style.space(8)
            spacing: Style.space(2)

            PlainText {
              width: parent.width
              text: strings.t("telemetry.sensor")
              color: root.secondaryText
              font.pixelSize: Style.font.caption
              elide: Text.ElideRight
            }

            Row {
              width: parent.width
              spacing: Style.space(5)

              Rectangle {
                width: Style.space(6)
                height: Style.space(6)
                radius: width / 2
                anchors.verticalCenter: parent.verticalCenter
                color: root.sensorHealthy()
                  ? Commons.Color.accent
                  : (root.sensorDegraded() ? Commons.Color.urgent : Commons.Color.warning)
              }

              PlainText {
                width: Math.max(0, parent.width - Style.space(11))
                text: strings.t("telemetry.sensorFormat")
                  .arg(root.sensorShortLabel())
                  .arg(root.sensorStatusLabel())
                color: root.sensorDegraded() ? Commons.Color.urgent : Commons.Color.popups.text
                font.pixelSize: Style.font.bodySmall
                font.bold: true
                elide: Text.ElideRight
              }
            }
          }
        }

        // Tile 2: Hexagon NPU latency & duty
        Rectangle {
          width: telemetryGrid.cellWidth
          height: npuCol.implicitHeight + Style.space(10)
          radius: telemetryGrid.tileRadius
          color: Style.normalFillFor(Commons.Color.popups.text, Commons.Color.accent)
          border.width: 1
          border.color: Util.alpha(Commons.Color.popups.text, 0.10)

          Column {
            id: npuCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: Style.space(8)
            anchors.rightMargin: Style.space(8)
            spacing: Style.space(2)

            PlainText {
              width: parent.width
              text: strings.t("telemetry.npu")
              color: root.secondaryText
              font.pixelSize: Style.font.caption
              elide: Text.ElideRight
            }

            PlainText {
              width: parent.width
              text: (root.semanticModel ? strings.t("telemetry.npuValueS1b") : strings.t("telemetry.npuValue"))
                .arg(Commons.I18n.formatNumber(root.avgNpuMs, 2))
                .arg(Commons.I18n.formatNumber(root.dutyPct, 1))
              color: Commons.Color.popups.text
              font.pixelSize: Style.font.bodySmall
              font.bold: true
              elide: Text.ElideRight
            }
          }
        }

        // Tile 3: Events scored + zero-slot Unix API requests
        Rectangle {
          width: telemetryGrid.cellWidth
          height: eventsCol.implicitHeight + Style.space(10)
          radius: telemetryGrid.tileRadius
          color: Style.normalFillFor(Commons.Color.popups.text, Commons.Color.accent)
          border.width: 1
          border.color: Util.alpha(Commons.Color.popups.text, 0.10)

          Column {
            id: eventsCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: Style.space(8)
            anchors.rightMargin: Style.space(8)
            spacing: Style.space(2)

            PlainText {
              width: parent.width
              text: root.apiActive ? strings.t("telemetry.eventsApi") : strings.t("telemetry.events")
              color: root.secondaryText
              font.pixelSize: Style.font.caption
              elide: Text.ElideRight
            }

            PlainText {
              width: parent.width
              text: root.apiActive
                ? strings.t("telemetry.eventsApiValue")
                    .arg(Commons.I18n.formatNumber(root.eventsTotal, 0))
                    .arg(Commons.I18n.formatNumber(root.apiRequests, 0))
                : Commons.I18n.formatNumber(root.eventsTotal, 0)
              color: Commons.Color.popups.text
              font.pixelSize: Style.font.bodySmall
              font.bold: true
              elide: Text.ElideRight
            }
          }
        }

        // Tile 4: Kill Chains / Intel IOCs
        Rectangle {
          width: telemetryGrid.cellWidth
          height: chainsCol.implicitHeight + Style.space(10)
          radius: telemetryGrid.tileRadius
          color: Style.normalFillFor(Commons.Color.popups.text, Commons.Color.accent)
          border.width: 1
          border.color: root.chainsTotal > 0
            ? Util.alpha(Commons.Color.urgent, 0.40)
            : Util.alpha(Commons.Color.popups.text, 0.10)

          Column {
            id: chainsCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: Style.space(8)
            anchors.rightMargin: Style.space(8)
            spacing: Style.space(2)

            PlainText {
              width: parent.width
              text: strings.t("telemetry.chainsIocs")
              color: root.secondaryText
              font.pixelSize: Style.font.caption
              elide: Text.ElideRight
            }

            PlainText {
              width: parent.width
              text: strings.t("telemetry.chainsIocsValue")
                .arg(Commons.I18n.formatNumber(root.chainsTotal, 0))
                .arg(Commons.I18n.formatNumber(root.intelIocs, 0))
              color: root.chainsTotal > 0 ? Commons.Color.urgent : Commons.Color.popups.text
              font.pixelSize: Style.font.bodySmall
              font.bold: true
              elide: Text.ElideRight
            }
          }
        }

        // Tile 5: Baseline + feedback
        Rectangle {
          width: telemetryGrid.cellWidth
          height: baselineCol.implicitHeight + Style.space(10)
          radius: telemetryGrid.tileRadius
          color: Style.normalFillFor(Commons.Color.popups.text, Commons.Color.accent)
          border.width: 1
          border.color: Util.alpha(Commons.Color.popups.text, 0.10)

          Column {
            id: baselineCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: Style.space(8)
            anchors.rightMargin: Style.space(8)
            spacing: Style.space(2)

            PlainText {
              width: parent.width
              text: strings.t("telemetry.learning")
              color: root.secondaryText
              font.pixelSize: Style.font.caption
              elide: Text.ElideRight
            }

            PlainText {
              width: parent.width
              text: strings.t("telemetry.learningValue")
                .arg(Commons.I18n.formatNumber(root.baselineSamples, 0))
                .arg(Commons.I18n.formatNumber(root.distillSamples, 0))
                .arg(Commons.I18n.formatNumber(root.activeSuppressions, 0))
              color: Commons.Color.popups.text
              font.pixelSize: Style.font.bodySmall
              font.bold: true
              elide: Text.ElideRight
            }
          }
        }

        // Tile 6: Tamper-evident Audit Chain
        Rectangle {
          width: telemetryGrid.cellWidth
          height: auditCol.implicitHeight + Style.space(10)
          radius: telemetryGrid.tileRadius
          color: root.auditOk
            ? Style.normalFillFor(Commons.Color.popups.text, Commons.Color.accent)
            : Util.alpha(Commons.Color.urgent, 0.14)
          border.width: 1
          border.color: root.auditOk
            ? Util.alpha(Commons.Color.popups.text, 0.10)
            : Util.alpha(Commons.Color.urgent, 0.50)

          Column {
            id: auditCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.verticalCenter: parent.verticalCenter
            anchors.leftMargin: Style.space(8)
            anchors.rightMargin: Style.space(8)
            spacing: Style.space(2)

            PlainText {
              width: parent.width
              text: strings.t("telemetry.audit")
              color: root.secondaryText
              font.pixelSize: Style.font.caption
              elide: Text.ElideRight
            }

            Row {
              width: parent.width
              spacing: Style.space(4)

              PlainText {
                text: root.auditOk ? "\u{F012C}" : "\u{F0028}"
                color: root.auditOk ? Commons.Color.accent : Commons.Color.urgent
                font.pixelSize: Style.font.bodySmall
                anchors.verticalCenter: parent.verticalCenter
              }

              PlainText {
                width: Math.max(0, parent.width - Style.space(16))
                text: root.auditOk
                  ? strings.t("telemetry.auditOk")
                  : strings.t("telemetry.auditTampered")
                color: root.auditOk ? Commons.Color.popups.text : Commons.Color.urgent
                font.pixelSize: Style.font.bodySmall
                font.bold: true
                elide: Text.ElideRight
              }
            }
          }
        }
      }

      PanelSeparator { foreground: Commons.Color.popups.text }

      // 3. Interactive Recent Incidents section header
      Item {
        width: parent.width
        implicitHeight: Math.max(incSectionLabel.implicitHeight, incSummaryLabel.implicitHeight)
        height: implicitHeight

        PanelSectionHeader {
          id: incSectionLabel
          anchors.left: parent.left
          anchors.verticalCenter: parent.verticalCenter
          foreground: Commons.Color.popups.text
          text: strings.t("section.incidents")
        }

        PlainText {
          id: incSummaryLabel
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
          text: root.incidentsSummaryText()
          color: root.alertsTotal > 0 ? Commons.Color.urgent : root.secondaryText
          font.pixelSize: Style.font.caption
        }
      }

      // Empty state when no incidents exist
      Rectangle {
        visible: root.recentIncidents.length === 0
        width: parent.width
        height: emptyRow.implicitHeight + Style.space(16)
        radius: Math.min(Style.cornerRadius, Style.space(6))
        color: Style.normalFillFor(Commons.Color.popups.text, Commons.Color.accent)
        border.width: 1
        border.color: Util.alpha(Commons.Color.popups.text, 0.10)

        Row {
          id: emptyRow
          anchors.left: parent.left
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
          anchors.leftMargin: Style.space(10)
          anchors.rightMargin: Style.space(10)
          spacing: Style.space(8)

          PlainText {
            text: "\u{F0565}"
            color: Commons.Color.accent
            font.pixelSize: Style.font.icon
            anchors.verticalCenter: parent.verticalCenter
          }

          PlainText {
            width: Math.max(0, parent.width - Style.space(26))
            text: strings.t("incidents.empty")
            color: root.secondaryText
            font.pixelSize: Style.font.bodySmall
            wrapMode: Text.Wrap
          }
        }
      }

      // Scroll-bounded interactive incident cards (up to 5)
      Item {
        id: incidentsContainer
        visible: root.recentIncidents.length > 0
        width: parent.width
        height: incidentsFlick.height

        Flickable {
          id: incidentsFlick
          width: parent.width
          height: Math.min(incidentsColumn.implicitHeight, Style.space(444))
          contentWidth: width
          contentHeight: incidentsColumn.implicitHeight
          clip: true
          boundsBehavior: Flickable.StopAtBounds
          interactive: contentHeight > height

          WheelScroll {
            flickable: incidentsFlick
          }

          Column {
            id: incidentsColumn
            width: incidentsFlick.width
            spacing: Style.space(6)

            Repeater {
              model: root.recentIncidents

            Rectangle {
              id: incCard
              required property var modelData

              readonly property int incId: root.safeInt(modelData.id)
              readonly property int incPid: root.safePositiveInt(modelData.pid)
              readonly property string incSev: String(modelData.severity || "warn")
              readonly property color sevTint: root.severityColor(incSev)
              readonly property bool pidFrozen: root.isPidFrozen(incPid, modelData.action)
              readonly property bool pidBusy: incPid > 1 && root.freezeActivePid === incPid
              readonly property string fbState: String(root.feedbackStateById[String(incId)] || "")
              readonly property var triageInfo: root.triageEntryFor(modelData)
              readonly property bool hasTriage: !!(triageInfo && triageInfo.analysis && triageInfo.analysis.length > 0)
              readonly property bool triageShown: root.isTriageExpanded(modelData)
              readonly property bool triageBusy: incId > 0 && root.triageRunningId === incId
              readonly property bool invBusy: incId > 0 && root.investigateRunningId === incId
              readonly property string timeStr: root.formatShortTime(modelData.ts)

              width: incidentsColumn.width
              height: cardBody.implicitHeight + Style.space(14)
              radius: Math.min(Style.cornerRadius, Style.space(6))
              color: cardClickMouse.containsMouse
                ? Util.alpha(Commons.Color.accent, 0.11)
                : Style.normalFillFor(Commons.Color.popups.text, Commons.Color.accent)
              border.width: 1
              border.color: cardClickMouse.containsMouse
                ? Util.alpha(Commons.Color.accent, 0.60)
                : (incSev === "alert"
                    ? Util.alpha(Commons.Color.urgent, 0.40)
                    : (incSev === "warn" ? Util.alpha(Commons.Color.warning, 0.30) : Util.alpha(Commons.Color.popups.text, 0.12)))

              Behavior on border.color {
                ColorAnimation { duration: Style.duration(140); easing.type: Easing.OutCubic }
              }

              // Full-card click target behind action buttons: click anywhere on the event to investigate
              MouseArea {
                id: cardClickMouse
                anchors.fill: parent
                hoverEnabled: true
                enabled: incCard.incId > 0
                cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                onClicked: root.investigateIncident(incCard.incId)
              }

              // Left severity bar
              Rectangle {
                anchors.left: parent.left
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.margins: Style.space(3)
                width: Style.space(3)
                radius: Math.min(Style.cornerRadius, Style.space(2))
                color: incCard.sevTint
              }

              Column {
                id: cardBody
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.leftMargin: Style.space(12)
                anchors.rightMargin: Style.space(8)
                anchors.topMargin: Style.space(7)
                spacing: Style.space(5)

                // Clickable header + subject area: click event to investigate in default Omarchy agent
                Item {
                  id: cardHeaderClickArea
                  width: parent.width
                  implicitHeight: cardHeaderStack.implicitHeight
                  height: implicitHeight

                  Column {
                    id: cardHeaderStack
                    width: parent.width
                    spacing: Style.space(4)

                    // Card Header: Severity badge + Engine tag + Status pills | Score + Time
                    Item {
                      width: parent.width
                      implicitHeight: Math.max(tagsRow.implicitHeight, scoreRow.implicitHeight)
                      height: implicitHeight

                      Row {
                        id: tagsRow
                        anchors.left: parent.left
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: Style.space(4)

                        // Severity badge
                        Rectangle {
                          radius: Math.min(Style.cornerRadius, Style.space(3))
                          color: Util.alpha(incCard.sevTint, 0.18)
                          width: sevText.implicitWidth + Style.space(8)
                          height: sevText.implicitHeight + Style.space(3)
                          anchors.verticalCenter: parent.verticalCenter

                          PlainText {
                            id: sevText
                            anchors.centerIn: parent
                            text: root.severityLabel(incCard.incSev)
                            color: incCard.sevTint
                            font.pixelSize: Style.font.caption
                            font.bold: true
                          }
                        }

                        // Engine tag
                        Rectangle {
                          radius: Math.min(Style.cornerRadius, Style.space(3))
                          color: Util.alpha(Commons.Color.popups.text, 0.09)
                          width: engText.implicitWidth + Style.space(8)
                          height: engText.implicitHeight + Style.space(3)
                          anchors.verticalCenter: parent.verticalCenter

                          PlainText {
                            id: engText
                            anchors.centerIn: parent
                            text: root.engineLabel(modelData.engine)
                            color: Commons.Color.popups.text
                            font.pixelSize: Style.font.caption
                          }
                        }

                        // Frozen indicator badge
                        Rectangle {
                          visible: incCard.pidFrozen
                          radius: Math.min(Style.cornerRadius, Style.space(3))
                          color: Util.alpha(Commons.Color.accent, 0.22)
                          width: frzText.implicitWidth + Style.space(8)
                          height: frzText.implicitHeight + Style.space(3)
                          anchors.verticalCenter: parent.verticalCenter

                          PlainText {
                            id: frzText
                            anchors.centerIn: parent
                            text: strings.t("badge.frozen")
                            color: Commons.Color.accent
                            font.pixelSize: Style.font.caption
                            font.bold: true
                          }
                        }

                        // Benign marked indicator badge
                        Rectangle {
                          visible: incCard.fbState === "done"
                          radius: Math.min(Style.cornerRadius, Style.space(3))
                          color: Util.alpha(Commons.Color.accent, 0.16)
                          width: benText.implicitWidth + Style.space(8)
                          height: benText.implicitHeight + Style.space(3)
                          anchors.verticalCenter: parent.verticalCenter

                          PlainText {
                            id: benText
                            anchors.centerIn: parent
                            text: strings.t("badge.benign")
                            color: Commons.Color.accent
                            font.pixelSize: Style.font.caption
                            font.bold: true
                          }
                        }
                      }

                      Row {
                        id: scoreRow
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: Style.space(6)

                        PlainText {
                          text: Commons.I18n.formatNumber(modelData.score, 2)
                          color: incCard.sevTint
                          font.pixelSize: Style.font.caption
                          font.bold: true
                        }

                        PlainText {
                          visible: incCard.timeStr.length > 0
                          text: incCard.timeStr
                          color: root.secondaryText
                          font.pixelSize: Style.font.caption
                        }

                        PlainText {
                          visible: incCard.incId > 0
                          text: "\u{F018D}"
                          color: cardClickMouse.containsMouse ? Commons.Color.accent : root.secondaryText
                          opacity: cardClickMouse.containsMouse ? 1.0 : 0.45
                          font.pixelSize: Style.font.caption
                        }
                      }
                    }

                    // Truncated subject line
                    PlainText {
                      width: parent.width
                      text: String(modelData.subject || "")
                      color: Commons.Color.popups.text
                      font.pixelSize: Style.font.bodySmall
                      font.bold: true
                      elide: Text.ElideRight
                    }
                  }
                }

                // Inline Tier-2 AI triage loading state
                Rectangle {
                  visible: incCard.triageBusy
                  width: parent.width
                  height: loadingText.implicitHeight + Style.space(10)
                  radius: Math.min(Style.cornerRadius, Style.space(4))
                  color: Util.alpha(Commons.Color.accent, 0.10)

                  PlainText {
                    id: loadingText
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.margins: Style.space(6)
                    text: strings.t("triage.loading")
                    color: Commons.Color.accent
                    font.pixelSize: Style.font.caption
                    wrapMode: Text.Wrap
                  }
                }

                // Inline / expandable Tier-2 AI triage snippet
                Rectangle {
                  visible: incCard.hasTriage && incCard.triageShown && !incCard.triageBusy
                  width: parent.width
                  height: triageCol.implicitHeight + Style.space(10)
                  radius: Math.min(Style.cornerRadius, Style.space(4))
                  color: Util.alpha(Commons.Color.accent, 0.08)
                  border.width: 1
                  border.color: Util.alpha(Commons.Color.accent, 0.24)

                  Column {
                    id: triageCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: Style.space(7)
                    anchors.rightMargin: Style.space(7)
                    spacing: Style.space(3)

                    PlainText {
                      width: parent.width
                      text: (incCard.triageInfo && incCard.triageInfo.model && incCard.triageInfo.wallMs > 0)
                        ? strings.t("triage.headerWithMeta")
                            .arg(incCard.triageInfo.model)
                            .arg(Commons.I18n.formatNumber(incCard.triageInfo.wallMs / 1000.0, 1))
                        : strings.t("triage.header")
                      color: Commons.Color.accent
                      font.pixelSize: Style.font.caption
                      font.bold: true
                      elide: Text.ElideRight
                    }

                    PlainText {
                      width: parent.width
                      text: incCard.triageInfo ? incCard.triageInfo.analysis : ""
                      color: Commons.Color.popups.text
                      font.pixelSize: Style.font.caption
                      wrapMode: Text.Wrap
                      maximumLineCount: 8
                      elide: Text.ElideRight
                    }
                  }
                }

                // Per-incident compact action buttons
                Row {
                  width: parent.width
                  spacing: Style.space(5)

                  Button {
                    bordered: true
                    foreground: Commons.Color.popups.text
                    accent: Commons.Color.accent
                    selected: incCard.fbState === "done"
                    iconText: incCard.fbState === "saving" ? "\u{F0450}" : "\u{F012C}"
                    iconSpinning: incCard.fbState === "saving"
                    text: incCard.fbState === "saving"
                      ? strings.t("action.benignSaving")
                      : (incCard.fbState === "done" ? strings.t("action.benignDone") : strings.t("action.benign"))
                    fontSize: Style.font.caption
                    iconSize: Style.font.caption
                    horizontalPadding: Style.space(7)
                    verticalPadding: Style.space(3)
                    enabled: incCard.incId > 0 && incCard.fbState !== "saving" && incCard.fbState !== "done"
                    opacity: incCard.fbState === "done" ? 0.85 : (enabled ? 1.0 : 0.5)
                    onClicked: root.markIncidentBenign(incCard.incId)
                  }

                  Button {
                    bordered: true
                    foreground: Commons.Color.popups.text
                    accent: Commons.Color.accent
                    selected: incCard.hasTriage && incCard.triageShown
                    iconText: incCard.triageBusy ? "\u{F0450}" : "\u{F09D1}"
                    iconSpinning: incCard.triageBusy
                    text: incCard.triageBusy
                      ? strings.t("action.aiLoading")
                      : (incCard.hasTriage
                          ? (incCard.triageShown ? strings.t("action.aiHide") : strings.t("action.aiShow"))
                          : strings.t("action.aiExplain"))
                    fontSize: Style.font.caption
                    iconSize: Style.font.caption
                    horizontalPadding: Style.space(7)
                    verticalPadding: Style.space(3)
                    enabled: incCard.incId > 0 && (!triageProc.running || incCard.hasTriage)
                    opacity: enabled ? 1.0 : 0.5
                    onClicked: {
                      if (incCard.hasTriage) root.toggleTriageCollapsed(incCard.incId)
                      else root.requestAiTriage(incCard.incId)
                    }
                    onRightClicked: root.requestAiTriage(incCard.incId)
                  }

                  Button {
                    bordered: true
                    foreground: Commons.Color.popups.text
                    accent: Commons.Color.accent
                    iconText: incCard.invBusy ? "\u{F0450}" : "\u{F018D}"
                    iconSpinning: incCard.invBusy
                    text: incCard.invBusy ? strings.t("action.investigating") : strings.t("action.investigate")
                    fontSize: Style.font.caption
                    iconSize: Style.font.caption
                    horizontalPadding: Style.space(7)
                    verticalPadding: Style.space(3)
                    tooltipText: strings.t("action.investigateTooltip").arg(Commons.I18n.formatNumber(incCard.incId, 0))
                    enabled: incCard.incId > 0
                    opacity: enabled ? 1.0 : 0.5
                    onClicked: root.investigateIncident(incCard.incId)
                  }

                  Button {
                    visible: incCard.incPid > 1
                    bordered: true
                    foreground: Commons.Color.popups.text
                    accent: incCard.pidFrozen ? Commons.Color.accent : Commons.Color.urgent
                    selected: incCard.pidFrozen
                    iconText: incCard.pidBusy
                      ? "\u{F0450}"
                      : (incCard.pidFrozen ? "\u{F040A}" : "\u{F0717}")
                    iconSpinning: incCard.pidBusy
                    text: incCard.pidBusy
                      ? (root.freezeActiveTarget ? strings.t("action.freezing") : strings.t("action.unfreezing"))
                      : (incCard.pidFrozen ? strings.t("action.unfreeze") : strings.t("action.freeze"))
                    fontSize: Style.font.caption
                    iconSize: Style.font.caption
                    horizontalPadding: Style.space(7)
                    verticalPadding: Style.space(3)
                    tooltipText: strings.t("badge.pid").arg(String(incCard.incPid))
                    enabled: !incCard.pidBusy
                    opacity: enabled ? 1.0 : 0.6
                    onClicked: root.toggleFreezePid(incCard.incPid, incCard.pidFrozen)
                  }
                }
              }
              }
            }
          }
        }

        EdgeMist {
          anchors.left: parent.left
          anchors.right: parent.right
          anchors.bottom: parent.bottom
          height: Style.space(18)
          edge: "bottom"
          tint: Commons.Color.popups.background
          visible: incidentsFlick.contentHeight > incidentsFlick.height
            && (incidentsFlick.contentY + incidentsFlick.height) < (incidentsFlick.contentHeight - 2)
        }
      }

      // 4. Transient feedback banner (visible only while an action reports status)
      Rectangle {
        visible: root.bannerKey.length > 0
        width: parent.width
        height: visible ? bannerLabel.implicitHeight + Style.space(10) : 0
        radius: Math.min(Style.cornerRadius, Style.space(5))
        color: root.bannerError
          ? Util.alpha(Commons.Color.urgent, 0.16)
          : Util.alpha(Commons.Color.accent, 0.14)
        border.width: 1
        border.color: root.bannerError
          ? Util.alpha(Commons.Color.urgent, 0.45)
          : Util.alpha(Commons.Color.accent, 0.35)

        PlainText {
          id: bannerLabel
          anchors.left: parent.left
          anchors.right: parent.right
          anchors.verticalCenter: parent.verticalCenter
          anchors.leftMargin: Style.space(8)
          anchors.rightMargin: Style.space(8)
          text: root.formatBannerText()
          color: root.bannerError ? Commons.Color.urgent : Commons.Color.popups.text
          font.pixelSize: Style.font.caption
          wrapMode: Text.Wrap
        }
      }

      PanelSeparator { foreground: Commons.Color.popups.text }

      // 5. Footer Action Bar: [Auto-Clip | Clean Clip | Retrain] + [Baseline | Incidents]
      Column {
        id: footerCol
        width: parent.width
        spacing: Style.space(6)

        Row {
          id: footerRow
          width: parent.width
          spacing: Style.space(6)

          readonly property real btnWidth: Math.floor((width - spacing * 2) / 3)

          Button {
            width: footerRow.btnWidth
            bordered: true
            selected: root.autoClip
            foreground: Commons.Color.popups.text
            accent: Commons.Color.accent
            iconText: root.autoClipPending ? "\u{F0450}" : "\u{F014F}"
            iconSpinning: root.autoClipPending
            text: root.autoClip ? strings.t("footer.autoClipOn") : strings.t("footer.autoClipOff")
            fontSize: Style.font.bodySmall
            iconSize: Style.font.iconSmall
            horizontalPadding: Style.space(6)
            verticalPadding: Style.space(5)
            tooltipText: strings.t("footer.autoClipTooltip")
            enabled: !root.autoClipPending
            opacity: enabled ? 1.0 : 0.6
            onClicked: root.toggleAutoClip()
          }

          Button {
            width: footerRow.btnWidth
            bordered: true
            foreground: Commons.Color.popups.text
            accent: Commons.Color.accent
            iconText: root.clipPending ? "\u{F0450}" : "\u{F014E}"
            iconSpinning: root.clipPending
            text: root.clipPending ? strings.t("footer.cleaningClip") : strings.t("footer.cleanClip")
            fontSize: Style.font.bodySmall
            iconSize: Style.font.iconSmall
            horizontalPadding: Style.space(6)
            verticalPadding: Style.space(5)
            enabled: !root.clipPending
            opacity: enabled ? 1.0 : 0.6
            onClicked: root.sanitizeClipboard()
          }

          Button {
            width: footerRow.btnWidth
            bordered: true
            foreground: Commons.Color.popups.text
            accent: Commons.Color.accent
            iconText: root.retrainPending ? "\u{F0450}" : "\u{F0453}"
            iconSpinning: root.retrainPending
            text: root.retrainPending ? strings.t("footer.retraining") : strings.t("footer.retrain")
            fontSize: Style.font.bodySmall
            iconSize: Style.font.iconSmall
            horizontalPadding: Style.space(6)
            verticalPadding: Style.space(5)
            tooltipText: strings.t("footer.retrainTooltip")
            enabled: !root.retrainPending
            opacity: enabled ? 1.0 : 0.6
            onClicked: root.triggerRetrain()
          }
        }

        Row {
          id: footerRow2
          width: parent.width
          spacing: Style.space(6)

          readonly property real btnWidth: Math.floor((width - spacing) / 2)

          Button {
            width: footerRow2.btnWidth
            bordered: true
            foreground: Commons.Color.popups.text
            accent: Commons.Color.accent
            iconText: "\u{F012A}"
            text: strings.t("footer.baseline")
            fontSize: Style.font.bodySmall
            iconSize: Style.font.iconSmall
            horizontalPadding: Style.space(6)
            verticalPadding: Style.space(5)
            onClicked: root.openBaselineTerminal()
          }

          Button {
            width: footerRow2.btnWidth
            bordered: true
            foreground: Commons.Color.popups.text
            accent: Commons.Color.accent
            iconText: "\u{F0279}"
            text: strings.t("footer.incidents")
            fontSize: Style.font.bodySmall
            iconSize: Style.font.iconSmall
            horizontalPadding: Style.space(6)
            verticalPadding: Style.space(5)
            onClicked: root.openIncidentsTerminal()
          }
        }
      }
    }
  }
}
