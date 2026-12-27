idf_component_register(SRCS "bridge.c"
                       INCLUDE_DIRS "." "../../../protocol"
                       REQUIRES esp_wifi esp_netif nvs_flash esp_driver_usb_serial_jtag esp_timer)
if(DEFINED SFA_CHANNEL)
  target_compile_definitions(${COMPONENT_LIB} PRIVATE SFA_CHANNEL=${SFA_CHANNEL})
endif()
