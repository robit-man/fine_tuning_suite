/* Play original 24 kHz mono PCM16 and record monotonic submission intervals. */

#include <inttypes.h>
#include <pulse/error.h>
#include <pulse/simple.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static uint64_t monotonic_ns(void)
{
    struct timespec stamp;
    if (clock_gettime(CLOCK_MONOTONIC, &stamp)) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)stamp.tv_sec * 1000000000 + stamp.tv_nsec;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s SINK ORIGINAL.pcm > playback.jsonl\n", argv[0]);
        return EXIT_FAILURE;
    }
    FILE *source = fopen(argv[2], "rb");
    if (!source) {
        perror("open reference PCM");
        return EXIT_FAILURE;
    }
    int error = 0;
    pa_sample_spec format = {.format = PA_SAMPLE_S16LE, .rate = 24000, .channels = 1};
    pa_buffer_attr buffer = {.maxlength = (uint32_t)-1, .tlength = 1920, .prebuf = (uint32_t)-1,
                             .minreq = 480, .fragsize = (uint32_t)-1};
    pa_simple *stream = pa_simple_new(NULL, "PhosphorAcousticClock", PA_STREAM_PLAYBACK, argv[1],
                                      "Calibration reference", &format, NULL, &buffer, &error);
    if (!stream) {
        fprintf(stderr, "Open playback: %s\n", pa_strerror(error));
        return EXIT_FAILURE;
    }
    uint64_t frames_written = 0;
    uint8_t pcm[480];
    size_t bytes;
    while ((bytes = fread(pcm, 1, sizeof(pcm), source)) != 0) {
        if (bytes % 2) {
            fprintf(stderr, "Reference PCM ends inside a sample.\n");
            return EXIT_FAILURE;
        }
        uint64_t before = monotonic_ns();
        if (pa_simple_write(stream, pcm, bytes, &error) < 0) {
            fprintf(stderr, "Play reference: %s\n", pa_strerror(error));
            return EXIT_FAILURE;
        }
        uint64_t after = monotonic_ns();
        printf("{\"frame\":%" PRIu64 ",\"samples\":%zu,\"submit_before_ns\":%" PRIu64 ",\"submit_after_ns\":%" PRIu64 "}\n",
               frames_written, bytes / 2, before, after);
        frames_written += bytes / 2;
    }
    if (ferror(source)) {
        perror("read reference PCM");
        return EXIT_FAILURE;
    }
    if (pa_simple_drain(stream, &error) < 0) {
        fprintf(stderr, "Drain reference playback: %s\n", pa_strerror(error));
        return EXIT_FAILURE;
    }
    printf("{\"frames_written\":%" PRIu64 ",\"drained_ns\":%" PRIu64 "}\n", frames_written, monotonic_ns());
    pa_simple_free(stream);
    return fclose(source) == 0 && fflush(stdout) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
