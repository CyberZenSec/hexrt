// hex-dictate-overlay.qml — Quickshell HUD for continuous Parakeet-on-HTP dictation.
//
// Run:  quickshell -p ${HEXRT_ROOT:-$HOME/Work/hexrt}/tools/hex-dictate-overlay.qml
// The HUD owns the hex-dictate process (the process inserts text with wtype),
// so run only one HUD at a time. Close the HUD (Ctrl-C / SIGTERM) to stop.
import QtQuick
import Quickshell
import Quickshell.Io
import Quickshell.Wayland

ShellRoot {
    id: root

    property string stateText: "starting…"
    property string partialText: ""
    property string finalText: ""
    property bool visibleHud: true
    property bool listening: false

    Process {
        id: dict
        command: [
            "${HEXRT_ROOT:-$HOME/Work/hexrt}/.venv/bin/python",
            "${HEXRT_ROOT:-$HOME/Work/hexrt}/tools/hex-dictate.py",
            "--json"
        ]
        running: true

        stdout: SplitParser {
            onRead: line => {
                let o = null;
                try { o = JSON.parse(line); } catch (e) { return; }
                if (o.type === "status") {
                    root.stateText = o.state || "";
                    if (o.state === "ready") {
                        root.listening = true;
                        root.stateText = "listening · " + (o.engine || "parakeet") + " · HTP";
                    } else if (o.state === "stopped") {
                        root.listening = false;
                        root.stateText = "stopped";
                        idleHide.restart();
                    }
                } else if (o.type === "partial") {
                    root.partialText = o.text || "";
                    root.visibleHud = true;
                    idleHide.restart();
                } else if (o.type === "final") {
                    root.finalText = (o.suppressed ? "⚠ " : "") + (o.text || "");
                    root.partialText = "";
                    root.visibleHud = true;
                    idleHide.restart();
                } else if (o.type === "error") {
                    root.stateText = "error: " + (o.error || "unknown");
                    root.visibleHud = true;
                    idleHide.restart();
                }
            }
        }
    }

    // Hide the card after a few idle seconds, but keep the process (and the
    // listening indicator) alive. Any new event brings it back.
    Timer {
        id: idleHide
        interval: 7000
        onTriggered: root.visibleHud = false
    }

    // A tiny always-on pill that reopens the card.
    PanelWindow {
        anchors { bottom: true; right: true }
        margins { bottom: 24; right: 24 }
        implicitWidth: 210
        implicitHeight: 40
        color: "transparent"
        visible: !root.visibleHud
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.exclusionMode: ExclusionMode.Ignore
        WlrLayershell.keyboardFocus: WlrKeyboardFocus.None

        Rectangle {
            anchors.fill: parent
            radius: 20
            color: "#CC11141B"
            border.color: root.listening ? "#6648E0A0" : "#44FFFFFF"
            border.width: 1

            Row {
                anchors.centerIn: parent
                spacing: 8
                Rectangle {
                    width: 9; height: 9; radius: 5
                    color: root.listening ? "#48E0A0" : "#888888"
                    anchors.verticalCenter: parent.verticalCenter
                }
                Text {
                    text: root.listening ? "dictating" : "dictation"
                    color: "#E8ECF2"
                    font.pixelSize: 13
                    font.weight: Font.Medium
                }
            }
            MouseArea {
                anchors.fill: parent
                onClicked: { root.visibleHud = true; idleHide.restart(); }
            }
        }
    }

    // Main HUD card.
    PanelWindow {
        anchors { bottom: true; left: true; right: true }
        margins { bottom: 48; left: 220; right: 220 }
        implicitHeight: root.partialText.length > 0 ? 92 : 72
        color: "transparent"
        visible: root.visibleHud
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.exclusionMode: ExclusionMode.Ignore
        WlrLayershell.keyboardFocus: WlrKeyboardFocus.None

        Rectangle {
            anchors.fill: parent
            radius: 14
            color: "#DD11141B"
            border.color: "#5548E0A0"
            border.width: 1

            Column {
                anchors.fill: parent
                anchors.margins: 14
                spacing: 6

                Row {
                    spacing: 8
                    Rectangle {
                        width: 9; height: 9; radius: 5
                        color: root.listening ? "#48E0A0" : "#888888"
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Text {
                        text: root.stateText
                        color: "#9AA4B2"
                        font.pixelSize: 12
                        font.letterSpacing: 0.6
                    }
                }

                Text {
                    width: parent.width
                    text: root.partialText.length > 0 ? root.partialText
                          : (root.finalText.length > 0 ? root.finalText : "speak…")
                    textFormat: Text.PlainText
                    color: root.partialText.length > 0 ? "#F5F7FA" : "#C9D1DB"
                    font.pixelSize: 18
                    font.weight: Font.Medium
                    wrapMode: Text.WordWrap
                    maximumLineCount: 2
                    elide: Text.ElideRight
                }
            }
        }
    }
}
