/* Capture PCM16 and the ALSA driver clock from a dedicated hardware input. */

#include <alsa/asoundlib.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static void check(int result, const char *operation)
{
    if (result < 0) {
        fprintf(stderr, "%s: %s\n", operation, snd_strerror(result));
        exit(EXIT_FAILURE);
    }
}

static unsigned int number(const char *value, unsigned int maximum)
{
    char *end;
    errno = 0;
    unsigned long parsed = strtoul(value, &end, 10);
    if (errno || end == value || *end || !parsed || parsed > maximum) {
        fprintf(stderr, "Invalid positive integer: %s\n", value);
        exit(EXIT_FAILURE);
    }
    return (unsigned int)parsed;
}

static uint64_t nanoseconds(struct timespec stamp)
{
    return (uint64_t)stamp.tv_sec * 1000000000 + stamp.tv_nsec;
}

static uint64_t monotonic_now(void)
{
    struct timespec stamp;
    if (clock_gettime(CLOCK_MONOTONIC, &stamp) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return nanoseconds(stamp);
}

static snd_pcm_uframes_t configure(snd_pcm_t *pcm, unsigned int rate, unsigned int channels)
{
    snd_pcm_hw_params_t *hw;
    snd_pcm_sw_params_t *sw;
    snd_pcm_uframes_t frames;
    unsigned int period_us = 10000, buffer_us = 200000;

    snd_pcm_hw_params_alloca(&hw);
    check(snd_pcm_hw_params_any(pcm, hw), "read capture capabilities");
    check(snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED), "set interleaved access");
    check(snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_S16_LE), "set PCM16 format");
    check(snd_pcm_hw_params_set_channels(pcm, hw, channels), "set capture channels");
    check(snd_pcm_hw_params_set_rate(pcm, hw, rate, 0), "set capture rate");
    check(snd_pcm_hw_params_set_period_time_near(pcm, hw, &period_us, NULL), "set capture period");
    check(snd_pcm_hw_params_set_buffer_time_near(pcm, hw, &buffer_us, NULL), "set capture buffer");
    check(snd_pcm_hw_params(pcm, hw), "apply capture hardware parameters");
    check(snd_pcm_hw_params_get_period_size(hw, &frames, NULL), "get actual capture period");

    snd_pcm_sw_params_alloca(&sw);
    check(snd_pcm_sw_params_current(pcm, sw), "read capture software parameters");
    check(snd_pcm_sw_params_set_tstamp_mode(pcm, sw, SND_PCM_TSTAMP_ENABLE), "enable capture timestamps");
    check(snd_pcm_sw_params_set_tstamp_type(pcm, sw, SND_PCM_TSTAMP_TYPE_MONOTONIC), "use CLOCK_MONOTONIC");
    check(snd_pcm_sw_params_set_avail_min(pcm, sw, frames), "set capture wakeup size");
    check(snd_pcm_sw_params(pcm, sw), "apply capture software parameters");
    return frames;
}

int main(int argc, char **argv)
{
    if (argc != 6) {
        fprintf(stderr, "Usage: %s hw:DEVICE RATE CHANNELS SECONDS OUTPUT.pcm > anchors.jsonl\n", argv[0]);
        return EXIT_FAILURE;
    }
    unsigned int rate = number(argv[2], 384000);
    unsigned int channels = number(argv[3], 32);
    uint64_t target = (uint64_t)rate * number(argv[4], 3600);
    snd_pcm_t *pcm;
    check(snd_pcm_open(&pcm, argv[1], SND_PCM_STREAM_CAPTURE, SND_PCM_NONBLOCK), "open capture device");
    if (snd_pcm_type(pcm) != SND_PCM_TYPE_HW) {
        fprintf(stderr, "Supply a direct ALSA hardware PCM device.\n");
        return EXIT_FAILURE;
    }
    check(snd_pcm_nonblock(pcm, 0), "set blocking capture reads");
    snd_pcm_uframes_t period = configure(pcm, rate, channels);
    size_t frame_size = channels * sizeof(int16_t);
    void *buffer = malloc(period * frame_size);
    FILE *recording = fopen(argv[5], "wbx");
    if (!buffer || !recording) {
        perror("create capture");
        return EXIT_FAILURE;
    }
    check(snd_pcm_prepare(pcm), "prepare capture");
    check(snd_pcm_start(pcm), "start capture");
    printf("{\"event\":\"start\",\"rate\":%u,\"channels\":%u,\"period_frames\":%lu,\"target_frames\":%" PRIu64 "}\n",
           rate, channels, period, target);
    fflush(stdout);

    uint64_t frames_read = 0;
    while (frames_read < target) {
        int ready = snd_pcm_wait(pcm, 2000);
        check(ready, "wait for capture period");
        if (!ready) {
            fprintf(stderr, "The capture device stopped delivering frames.\n");
            return EXIT_FAILURE;
        }
        snd_pcm_uframes_t available;
        snd_htimestamp_t stamp;
        uint64_t queried_at = monotonic_now();
        check(snd_pcm_htimestamp(pcm, &available, &stamp), "read capture timestamp");
        uint64_t query_finished = monotonic_now();
        if (!available)
            continue;
        snd_pcm_uframes_t requested = available < period ? available : period;
        if (target - frames_read < requested)
            requested = target - frames_read;
        snd_pcm_sframes_t captured = snd_pcm_readi(pcm, buffer, requested);
        check(captured, "read capture frames");
        if (fwrite(buffer, frame_size, captured, recording) != (size_t)captured) {
            perror("write capture frames");
            return EXIT_FAILURE;
        }
        printf("{\"event\":\"anchor\",\"frame\":%" PRIu64 ",\"driver_timestamp_ns\":%" PRIu64
               ",\"query_start_ns\":%" PRIu64 ",\"query_end_ns\":%" PRIu64 "}\n",
               frames_read + available, nanoseconds(stamp), queried_at, query_finished);
        frames_read += captured;
    }
    if (fclose(recording) != 0) {
        perror("close capture");
        return EXIT_FAILURE;
    }
    check(snd_pcm_close(pcm), "close capture device");
    free(buffer);
    printf("{\"event\":\"complete\",\"frames_written\":%" PRIu64 "}\n", frames_read);
    return fflush(stdout) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
