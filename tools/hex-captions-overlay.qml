// hex-captions-overlay.qml — Hyprland / Quickshell Wayland Layer-Shell Live Captions Overlay
// Run with: quickshell -p ${HEXRT_ROOT:-$HOME/Work/hexrt}/tools/hex-captions-overlay.qml
import QtQuick
import Quickshell
import Quickshell.Io
import Quickshell.Wayland

ShellRoot {
    id: root
    property string captionText: "Listening on Hexagon HTP v73..."

    Process {
        id: capProc
        command: ["${HEXRT_ROOT:-$HOME/Work/hexrt}/.venv/bin/python", "${HEXRT_ROOT:-$HOME/Work/hexrt}/tools/hex-captions.py", "--json"]
        running: true
        stdout: SplitParser {
            onRead: line => {
                try {
                    const obj = JSON.parse(line);
                    if (obj.text && obj.text.length > 0) root.captionText = obj.text;
                } catch (e) {}
            }
        }
    }

    PanelWindow {
        anchors { bottom: true; left: true; right: true }
        margins { bottom: 48; left: 240; right: 240 }
        implicitHeight: 68
        color: "transparent"
        WlrLayershell.layer: WlrLayer.Overlay
        WlrLayershell.exclusionMode: ExclusionMode.Ignore

        Rectangle {
            anchors.fill: parent
            radius: 12
            color: "#CC11141B"
            border.color: "#44FFFFFF"
            border.width: 1

            Text {
                anchors.centerIn: parent
                width: parent.width - 32
                text: root.captionText
                textFormat: Text.PlainText
                color: "#F5F7FA"
                font.pixelSize: 18
                font.weight: Font.Medium
                horizontalAlignment: Text.AlignHCenter
                elide: Text.ElideLeft
                maximumLineCount: 2
                wrapMode: Text.WordWrap
            }
        }
    }
}
