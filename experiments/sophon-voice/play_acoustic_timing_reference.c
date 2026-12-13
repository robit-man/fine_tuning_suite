/* Play the original PCM through PulseAudio and journal fresh playback clock queries. */

#include <inttypes.h>
#include <pulse/pulseaudio.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

struct playback {
    int ended;
    int failed;
    unsigned int underflows;
    unsigned int queries;
    uint64_t requested_ns;
};

static uint64_t monotonic_ns(void)
{
    struct timespec stamp;
    if (clock_gettime(CLOCK_MONOTONIC, &stamp) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)stamp.tv_sec * 1000000000 + stamp.tv_nsec;
}

static void underflow(pa_stream *stream, void *userdata)
{
    (void)stream;
    struct playback *run = userdata;
    run->underflows++;
    printf("{\"event\":\"underflow\",\"monotonic_ns\":%" PRIu64 "}\n", monotonic_ns());
}

static void timing(pa_stream *stream, int ok, void *userdata)
{
    struct playback *run = userdata;
    pa_usec_t playback_usec;
    const pa_timing_info *info = pa_stream_get_timing_info(stream);
    if (ok && info && !info->read_index_corrupt && !info->write_index_corrupt
        && pa_stream_get_time(stream, &playback_usec) >= 0) {
        uint64_t observed_ns = monotonic_ns();
        printf("{\"event\":\"timing\",\"request_ns\":%" PRIu64 ",\"observed_ns\":%" PRIu64
               ",\"playback_usec\":%" PRIu64 ",\"sink_usec\":%" PRIu64
               ",\"transport_usec\":%" PRIu64 ",\"playing\":%d,\"underflows\":%u}\n",
               run->requested_ns, observed_ns, playback_usec, info->sink_usec,
               info->transport_usec, info->playing, run->underflows);
        run->queries++;
    }
}

static void drained(pa_stream *stream, int ok, void *userdata)
{
    (void)stream;
    struct playback *run = userdata;
    run->failed = !ok;
    run->ended = 1;
}

static int prequeue_audio(pa_stream *stream, FILE *source, uint64_t total, uint64_t *frames)
{
    uint8_t pcm[480];
    while (*frames < total) {
        size_t writable = pa_stream_writable_size(stream);
        if (writable == (size_t)-1) {
            return -1;
        }
        size_t available = writable / 2;
        if (!available) {
            return 0;
        }
        size_t samples = available < sizeof(pcm) / 2 ? available : sizeof(pcm) / 2;
        if (total - *frames < samples) {
            samples = total - *frames;
        }
        const size_t bytes = samples * 2;
        if (fread(pcm, 1, bytes, source) != bytes) {
            fprintf(stderr, "Invalid original PCM file.\n");
            return -1;
        }
        uint64_t before = monotonic_ns();
        if (pa_stream_write(stream, pcm, bytes, NULL, 0, PA_SEEK_RELATIVE) < 0) {
            fprintf(stderr, "Could not write reference PCM.\n");
            return -1;
        }
        uint64_t after = monotonic_ns();
        printf("{\"event\":\"write\",\"frame\":%" PRIu64 ",\"samples\":%zu,\"submit_before_ns\":%" PRIu64
               ",\"submit_after_ns\":%" PRIu64 "}\n", *frames, bytes / 2, before, after);
        *frames += bytes / 2;
    }
    return 1;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s SINK ORIGINAL.pcm > playback.jsonl\n", argv[0]);
        return EXIT_FAILURE;
    }
    FILE *source = fopen(argv[2], "rb");
    pa_mainloop *loop = pa_mainloop_new();
    if (!source || !loop) {
        fprintf(stderr, "Could not open reference PCM or initialize playback.\n");
        return EXIT_FAILURE;
    }
    if (fseek(source, 0, SEEK_END) != 0) {
        return EXIT_FAILURE;
    }
    long source_bytes = ftell(source);
    if (source_bytes <= 0 || source_bytes > 480000 || source_bytes % 2 || fseek(source, 0, SEEK_SET) != 0) {
        fprintf(stderr, "Provide up to ten seconds of original mono PCM16 at 24 kHz.\n");
        return EXIT_FAILURE;
    }
    pa_context *context = pa_context_new(pa_mainloop_get_api(loop), "PhosphorAcousticTiming");
    if (!context || pa_context_connect(context, NULL, PA_CONTEXT_NOAUTOSPAWN, NULL) < 0) {
        fprintf(stderr, "Could not connect to the current audio session.\n");
        return EXIT_FAILURE;
    }
    while (pa_context_get_state(context) != PA_CONTEXT_READY) {
        if (!PA_CONTEXT_IS_GOOD(pa_context_get_state(context)) || pa_mainloop_iterate(loop, 1, NULL) < 0) {
            return EXIT_FAILURE;
        }
    }
    pa_sample_spec format = {.format = PA_SAMPLE_S16LE, .rate = 24000, .channels = 1};
    pa_stream *stream = pa_stream_new(context, "Original speech timing reference", &format, NULL);
    pa_buffer_attr buffer = {.maxlength = (uint32_t)-1, .tlength = source_bytes + 960, .prebuf = 0,
                             .minreq = 480, .fragsize = (uint32_t)-1};
    pa_cvolume volume;
    pa_cvolume_set(&volume, format.channels, PA_VOLUME_NORM);
    if (!stream || pa_stream_connect_playback(stream, argv[1], &buffer, PA_STREAM_START_CORKED | PA_STREAM_DONT_MOVE,
                                             &volume, NULL) < 0) {
        fprintf(stderr, "Could not open the selected sink.\n");
        return EXIT_FAILURE;
    }
    while (pa_stream_get_state(stream) != PA_STREAM_READY) {
        if (!PA_STREAM_IS_GOOD(pa_stream_get_state(stream)) || pa_mainloop_iterate(loop, 1, NULL) < 0) {
            return EXIT_FAILURE;
        }
    }

    struct playback run = {0};
    uint64_t frames = 0;
    const struct timespec wait = {.tv_sec = 0, .tv_nsec = 3000000};
    const uint64_t prequeue_deadline = monotonic_ns() + 3000000000;
    pa_stream_set_underflow_callback(stream, underflow, &run);
    while (frames < (uint64_t)source_bytes / 2) {
        if (pa_mainloop_iterate(loop, 0, NULL) < 0 || !PA_STREAM_IS_GOOD(pa_stream_get_state(stream))
            || prequeue_audio(stream, source, (uint64_t)source_bytes / 2, &frames) < 0) {
            return EXIT_FAILURE;
        }
        if (frames < (uint64_t)source_bytes / 2) {
            if (monotonic_ns() >= prequeue_deadline) {
                fprintf(stderr, "The selected sink could not hold the complete corked reference.\n");
                return EXIT_FAILURE;
            }
            nanosleep(&wait, NULL);
        }
    }
    pa_operation *start = pa_stream_cork(stream, 0, NULL, NULL);
    pa_operation *drain = pa_stream_drain(stream, drained, &run);
    if (!start || !drain) {
        return EXIT_FAILURE;
    }
    pa_operation_unref(start);
    pa_operation *request = NULL;
    const uint64_t playback_deadline = monotonic_ns() + 20000000000;
    while (!run.ended) {
        if (monotonic_ns() >= playback_deadline) {
            fprintf(stderr, "The selected sink did not finish playback.\n");
            return EXIT_FAILURE;
        }
        if (pa_mainloop_iterate(loop, 0, NULL) < 0 || !PA_STREAM_IS_GOOD(pa_stream_get_state(stream))) {
            return EXIT_FAILURE;
        }
        if (request && pa_operation_get_state(request) != PA_OPERATION_RUNNING) {
            pa_operation_unref(request);
            request = NULL;
        }
        if (!request && !run.ended) {
            run.requested_ns = monotonic_ns();
            request = pa_stream_update_timing_info(stream, timing, &run);
            if (!request) {
                return EXIT_FAILURE;
            }
        }
        nanosleep(&wait, NULL);
    }
    printf("{\"event\":\"complete\",\"frames_written\":%" PRIu64 ",\"drained_ns\":%" PRIu64
           ",\"timing_queries\":%u,\"underflows\":%u}\n",
           frames, monotonic_ns(), run.queries, run.underflows);
    if (request) pa_operation_unref(request);
    pa_operation_unref(drain);
    pa_stream_disconnect(stream);
    pa_stream_unref(stream);
    pa_context_disconnect(context);
    pa_context_unref(context);
    pa_mainloop_free(loop);
    return fclose(source) == 0 && fflush(stdout) == 0 && run.queries && !run.failed ? EXIT_SUCCESS : EXIT_FAILURE;
}
