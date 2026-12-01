#include <stdio.h>
#include "heclib.h"

struct GaugeRecord {
    const char *gauge;
    const char *path;
};

static const struct GaugeRecord records[] = {
    {"thebes_flow", "/MISSISSIPPI RIVER/THEBES/FLOW//1DAY/OBS/"},
    {"dam53_flow", "/OHIO RIVER/L&D 53 TW/FLOW//1DAY/OBS/"},
    {"hickman", "/MISSISSIPPI RIVER/HICKMAN/STAGE//1DAY/OBS/"},
    {"thompson_landing", "/MISSISSIPPI/THOMPSON LANDING/STAGE//1DAY/OBS/"},
    {"birds_point", "/MISSISSIPPI/BIRDS POINT/STAGE//1DAY/OBS/"},
    {"cairo", "/MISSISSIPPI RIVER/CAIRO/STAGE//1DAY/OBS/"},
    {"thebes", "/MISSISSIPPI/THEBES/STAGE//1DAY/OBS/"},
    {"dam53", "/OHIO RIVER/L&D 53 TW/STAGE//1DAY/OBS/"},
};

static int extract(long long *file, FILE *out, struct GaugeRecord record)
{
    zStructTimeSeries *series = zstructTsNewTimes(record.path, "01Oct1984", "0000",
                                                  "01Oct1985", "0000");
    int status = ztsRetrieve(file, series, 0, 2, 0);
    if (status != 0 || series->timeIntervalSeconds != 86400 || !series->doubleValues) {
        fprintf(stderr, "Could not read the daily series %s (DSS status %d)\n", record.path, status);
        zstructFree(series);
        return 1;
    }
    for (int i = 0; i < series->numberValues; ++i) {
        const double value = series->doubleValues[i];
        if (zisMissingDouble(value)) {
            continue;
        }
        int seconds = series->startTimeSeconds + i * series->timeIntervalSeconds;
        int julian = series->startJulianDate + seconds / 86400;
        seconds %= 86400;
        int year, month, day;
        julianToYearMonthDay(julian, &year, &month, &day);
        fprintf(out, "%s,%04d-%02d-%02dT%02d:%02d:%02d,%.12g,%s,%s\n", record.gauge,
                year, month, day, seconds / 3600, seconds / 60 % 60, seconds % 60,
                value, series->units ? series->units : "", series->type ? series->type : "");
    }
    zstructFree(series);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s MissOhioRiv.dss gauges.csv\n", argv[0]);
        return 1;
    }
    FILE *out = fopen(argv[2], "w");
    if (!out) {
        perror(argv[2]);
        return 1;
    }
    long long file[250] = {0};
    int status = hec_dss_zopen(file, argv[1]);
    if (status == 0) {
        fputs("gauge,archive_time,value,units,type\n", out);
        for (size_t i = 0; i < sizeof(records) / sizeof(records[0]); ++i) {
            status |= extract(file, out, records[i]);
        }
        zclose(file);
    }
    if (fclose(out) || status) {
        return 1;
    }
    return 0;
}
