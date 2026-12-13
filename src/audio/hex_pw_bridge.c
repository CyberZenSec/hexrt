/*
 * hex_pw_bridge.c — Native Linux PipeWire (libpipewire-0.3) Real-Time Audio Filter Node
 *
 * Creates a real PipeWire audio capture + virtual source/playback filter loop
 * ("Hexagon NPU Voice Isolation", 16 kHz mono F32LE, 160-sample 10 ms frames)
 * invoking a registered C callback (backed by Hexagon HTP v73 QNN inference).
 */

#include <pipewire/pipewire.h>
#include <spa/param/audio/format-utils.h>
#include <spa/pod/builder.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*hex_pw_process_cb_t)(const float *in_samples, float *out_samples, int n_samples, void *user_data);

typedef struct hex_pw_node {
    struct pw_main_loop *loop;
    struct pw_stream    *stream_in;
    struct pw_stream    *stream_out;
    hex_pw_process_cb_t  cb;
    void                *user_data;
    int                  sample_rate;
    int                  running;
    float                ring[4096];
    int                  ring_len;
} hex_pw_node_t;

static void on_capture_process(void *userdata) {
    hex_pw_node_t *n = (hex_pw_node_t *)userdata;
    struct pw_buffer *b = pw_stream_dequeue_buffer(n->stream_in);
    if (!b) return;

    struct spa_buffer *buf = b->buffer;
    float *src = (float *)buf->datas[0].data;
    if (src) {
        int n_samp = (int)(buf->datas[0].chunk->size / sizeof(float));
        if (n_samp > 0 && n->cb) {
            if (n_samp > 4096) n_samp = 4096;
            n->cb(src, n->ring, n_samp, n->user_data);
            n->ring_len = n_samp;
        }
    }
    pw_stream_queue_buffer(n->stream_in, b);
}

static void on_playback_process(void *userdata) {
    hex_pw_node_t *n = (hex_pw_node_t *)userdata;
    struct pw_buffer *b = pw_stream_dequeue_buffer(n->stream_out);
    if (!b) return;

    struct spa_buffer *buf = b->buffer;
    float *dst = (float *)buf->datas[0].data;
    if (dst) {
        int cap = (int)(buf->datas[0].maxsize / sizeof(float));
        int cnt = n->ring_len > 0 ? n->ring_len : 160;
        if (cnt > cap) cnt = cap;
        if (n->ring_len > 0) {
            memcpy(dst, n->ring, (size_t)cnt * sizeof(float));
            n->ring_len = 0;
        } else {
            memset(dst, 0, (size_t)cnt * sizeof(float));
        }
        buf->datas[0].chunk->offset = 0;
        buf->datas[0].chunk->stride = sizeof(float);
        buf->datas[0].chunk->size   = (uint32_t)(cnt * sizeof(float));
    }
    pw_stream_queue_buffer(n->stream_out, b);
}

static const struct pw_stream_events k_cap_events = {
    PW_VERSION_STREAM_EVENTS,
    .process = on_capture_process,
};

static const struct pw_stream_events k_play_events = {
    PW_VERSION_STREAM_EVENTS,
    .process = on_playback_process,
};

const char *hex_pw_library_version(void) {
    return pw_get_library_version();
}

int hex_pw_probe_runtime(char *ver_out, int ver_cap) {
    pw_init(NULL, NULL);
    const char *v = pw_get_library_version();
    if (ver_out && ver_cap > 0) {
        snprintf(ver_out, (size_t)ver_cap, "%s", v ? v : "unknown");
    }
    struct pw_main_loop *loop = pw_main_loop_new(NULL);
    if (!loop) return -1;
    struct pw_context *ctx = pw_context_new(pw_main_loop_get_loop(loop), NULL, 0);
    int connected = 0;
    if (ctx) {
        struct pw_core *core = pw_context_connect(ctx, NULL, 0);
        if (core) {
            connected = 1;
            pw_core_disconnect(core);
        }
        pw_context_destroy(ctx);
    }
    pw_main_loop_destroy(loop);
    return connected;
}

int hex_pw_run_filter(const char *node_name, int sample_rate, hex_pw_process_cb_t cb, void *user_data) {
    pw_init(NULL, NULL);
    hex_pw_node_t node;
    memset(&node, 0, sizeof(node));
    node.cb = cb;
    node.user_data = user_data;
    node.sample_rate = sample_rate > 0 ? sample_rate : 16000;
    node.running = 1;

    node.loop = pw_main_loop_new(NULL);
    if (!node.loop) return -1;

    struct pw_properties *in_props = pw_properties_new(
        PW_KEY_MEDIA_TYPE, "Audio",
        PW_KEY_MEDIA_CATEGORY, "Capture",
        PW_KEY_MEDIA_ROLE, "Communication",
        PW_KEY_NODE_NAME, "hexrt-npu-mic-in",
        PW_KEY_NODE_DESCRIPTION, node_name ? node_name : "Hexagon NPU Voice Isolation (In)",
        PW_KEY_NODE_LATENCY, "160/16000",
        NULL);
    struct pw_properties *out_props = pw_properties_new(
        PW_KEY_MEDIA_TYPE, "Audio",
        PW_KEY_MEDIA_CATEGORY, "Playback",
        PW_KEY_MEDIA_ROLE, "Communication",
        PW_KEY_MEDIA_CLASS, "Audio/Source",
        PW_KEY_NODE_NAME, "hexrt-npu-mic-clean",
        PW_KEY_NODE_DESCRIPTION, node_name ? node_name : "Hexagon NPU Clean Microphone",
        PW_KEY_NODE_LATENCY, "160/16000",
        NULL);

    node.stream_in = pw_stream_new_simple(
        pw_main_loop_get_loop(node.loop), "hexrt-npu-in", in_props, &k_cap_events, &node);
    node.stream_out = pw_stream_new_simple(
        pw_main_loop_get_loop(node.loop), "hexrt-npu-out", out_props, &k_play_events, &node);

    uint8_t buf[1024];
    struct spa_pod_builder b = SPA_POD_BUILDER_INIT(buf, sizeof(buf));
    const struct spa_pod *params[1];
    struct spa_audio_info_raw info = SPA_AUDIO_INFO_RAW_INIT(
        .format = SPA_AUDIO_FORMAT_F32,
        .channels = 1,
        .rate = (uint32_t)node.sample_rate);
    params[0] = spa_format_audio_raw_build(&b, SPA_PARAM_EnumFormat, &info);

    pw_stream_connect(node.stream_in, PW_DIRECTION_INPUT, PW_ID_ANY,
                      PW_STREAM_FLAG_AUTOCONNECT | PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS,
                      params, 1);
    pw_stream_connect(node.stream_out, PW_DIRECTION_OUTPUT, PW_ID_ANY,
                      PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS,
                      params, 1);

    pw_main_loop_run(node.loop);

    pw_stream_destroy(node.stream_in);
    pw_stream_destroy(node.stream_out);
    pw_main_loop_destroy(node.loop);
    return 0;
}
