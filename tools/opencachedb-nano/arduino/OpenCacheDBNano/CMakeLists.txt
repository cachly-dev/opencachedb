# ESP-IDF component. Run scripts/build-esp32c6.sh first.
idf_component_register(SRCS "src/ocdb_bench.c"
                       INCLUDE_DIRS "src"
                       REQUIRES esp_partition esp_timer freertos heap)
add_prebuilt_library(ocdb_nano "src/esp32c6/libocdb_nano.a")
target_link_libraries(${COMPONENT_LIB} PRIVATE ocdb_nano)
