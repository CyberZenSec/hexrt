import QtQuick
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui

BarWidget {
  id: root
  moduleName: "cyberzensec.npu"
  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  property real npuBusy: 0
  property real hvxBusy: 0
  property real hmxBusy: 0
  property real clockMhz: 0
  property real nspTempC: 0
  property real powerW: 0
  property bool cdspOnline: false
  property bool popupOpen: false
  property string hexstatPath: "hexstat"

  function close() { popupOpen = false }

  function safeNumber(v, lo, hi) {
    var n = Number(v)
    if (!isFinite(n)) return lo
    if (n < lo) return lo
    if (n > hi) return hi
    return n
  }

  function applySampleLine(line) {
    if (!line || line.length > 2048) return
    try {
      var obj = JSON.parse(line)
      if (!obj || typeof obj !== "object") return
      root.cdspOnline = obj.cdsp_running === true
      root.npuBusy = safeNumber(obj.npu_busy_pct, 0, 100)
      root.hvxBusy = safeNumber(obj.hvx_busy_pct, 0, 100)
      root.hmxBusy = safeNumber(obj.hmx_busy_pct, 0, 100)
      root.clockMhz = safeNumber(obj.cdsp_clk_mhz, 0, 5000)
      root.nspTempC = safeNumber(obj.nsp_temp_c, 0, 150)
      root.powerW = safeNumber(obj.battery_power_w, 0, 200)
    } catch (e) {
      // Ignore malformed lines
    }
  }

  Commons.Translations { id: strings; directory: Qt.resolvedUrl("i18n") }

  Process {
    id: streamProc
    command: [root.hexstatPath, "--json", "--interval", "1000"]
    running: true
    stdout: SplitParser {
      onRead: function(line) { root.applySampleLine(line) }
    }
    onExited: restartTimer.restart()
  }

  Timer {
    id: restartTimer
    interval: 5000
    repeat: false
    onTriggered: streamProc.running = true
  }

  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    text: "\u{F061A} " + Commons.I18n.formatNumber(Math.round(root.npuBusy), 0) + "%"
    active: root.npuBusy >= 50 || root.nspTempC >= 80
    tooltipText: strings.t("tooltip")
      .arg(Commons.I18n.formatNumber(Math.round(root.npuBusy), 0))
      .arg(Commons.I18n.formatNumber(Math.round(root.hvxBusy), 0))
      .arg(Commons.I18n.formatNumber(Math.round(root.hmxBusy), 0))
      .arg(Commons.I18n.formatNumber(root.nspTempC, 1))
    onPressed: function(mouseButton) {
      if (mouseButton === Qt.RightButton) {
        if (root.bar) root.bar.run("omarchy-launch-floating-terminal-with-presentation btop")
      } else {
        root.popupOpen = !root.popupOpen
      }
    }
  }

  PopupCard {
    id: popup
    anchorItem: root
    bar: root.bar
    owner: root
    open: root.popupOpen
    contentWidth: popup.fittedContentWidth(Style.space(260))
    contentHeight: popup.fittedContentHeight(column.implicitHeight)

    Column {
      id: column
      width: parent.width
      spacing: Style.space(6)

      Text {
        textFormat: Text.PlainText
        text: strings.t("title")
        color: Commons.Color.popups.text
        font.family: Style.font.family
        font.pixelSize: Style.font.subtitle
        font.bold: true
      }

      Text {
        textFormat: Text.PlainText
        text: root.cdspOnline ? strings.t("status.running") : strings.t("status.offline")
        color: Commons.Color.muted
        font.family: Style.font.family
        font.pixelSize: Style.font.bodySmall
      }

      Grid {
        columns: 2
        columnSpacing: Style.space(16)
        rowSpacing: Style.space(4)
        width: parent.width

        Text { textFormat: Text.PlainText; text: strings.t("npu"); color: Commons.Color.muted; font.family: Style.font.family; font.pixelSize: Style.font.body }
        Text { textFormat: Text.PlainText; text: Commons.I18n.formatNumber(root.npuBusy, 1) + "%"; color: Commons.Color.popups.text; font.family: Style.font.family; font.pixelSize: Style.font.body; font.bold: true }

        Text { textFormat: Text.PlainText; text: strings.t("hvx"); color: Commons.Color.muted; font.family: Style.font.family; font.pixelSize: Style.font.body }
        Text { textFormat: Text.PlainText; text: Commons.I18n.formatNumber(root.hvxBusy, 1) + "%"; color: Commons.Color.popups.text; font.family: Style.font.family; font.pixelSize: Style.font.body }

        Text { textFormat: Text.PlainText; text: strings.t("hmx"); color: Commons.Color.muted; font.family: Style.font.family; font.pixelSize: Style.font.body }
        Text { textFormat: Text.PlainText; text: Commons.I18n.formatNumber(root.hmxBusy, 1) + "%"; color: Commons.Color.popups.text; font.family: Style.font.family; font.pixelSize: Style.font.body }

        Text { textFormat: Text.PlainText; text: strings.t("clock"); color: Commons.Color.muted; font.family: Style.font.family; font.pixelSize: Style.font.body }
        Text { textFormat: Text.PlainText; text: Commons.I18n.formatNumber(root.clockMhz, 0) + " MHz"; color: Commons.Color.popups.text; font.family: Style.font.family; font.pixelSize: Style.font.body }

        Text { textFormat: Text.PlainText; text: strings.t("temp"); color: Commons.Color.muted; font.family: Style.font.family; font.pixelSize: Style.font.body }
        Text { textFormat: Text.PlainText; text: Commons.I18n.formatNumber(root.nspTempC, 1) + " °C"; color: Commons.Color.popups.text; font.family: Style.font.family; font.pixelSize: Style.font.body }

        Text { textFormat: Text.PlainText; text: strings.t("power"); color: Commons.Color.muted; font.family: Style.font.family; font.pixelSize: Style.font.body }
        Text { textFormat: Text.PlainText; text: Commons.I18n.formatNumber(root.powerW, 2) + " W"; color: Commons.Color.popups.text; font.family: Style.font.family; font.pixelSize: Style.font.body }
      }

      Text {
        textFormat: Text.PlainText
        text: strings.t("hint.click")
        color: Commons.Color.muted
        font.family: Style.font.family
        font.pixelSize: Style.font.bodySmall
        wrapMode: Text.Wrap
        width: parent.width
      }
    }
  }
}
