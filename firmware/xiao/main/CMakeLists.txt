idf_component_register(SRCS "main.c" "cam.c" "stream.c" "ctrl.c" "cfgstore.c"
                       INCLUDE_DIRS "."
                       PRIV_REQUIRES esp32-camera esp_wifi esp_netif nvs_flash esp_timer esp_driver_tsens)
