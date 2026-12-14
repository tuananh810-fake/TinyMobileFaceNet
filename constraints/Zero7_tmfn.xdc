## =============================================================================
## Zero7_tmfn.xdc - Physical Pinout & Timing Constraints for ZERO7 Board
## Target FPGA : AMD Spartan-7 XC7S25CSGA225-1 (Bank 15 & Bank 34 = LVCMOS33)
## System Top  : tmfn_system_top (clk_wiz_0 MMCM + tmfn_host_bridge + tmfn_top)
## Source Ref  : ZERO7FPGA_Connection-table_261109_001 (Header 40-pin J6 <-> RPi 5)
## =============================================================================

# 1. Onboard 20 MHz Crystal Oscillator (X1 -> B13) -> Vivado Clocking Wizard MMCM (x5 -> 100 MHz)
set_property -dict { PACKAGE_PIN B13 IOSTANDARD LVCMOS33 } [get_ports CLK_20M_i]
create_clock -period 50.000 -name clk_20m_pin [get_ports CLK_20M_i]

# 2. SPI0 Slave Interface on 40-pin Raspberry Pi Header J6 (Bank 15, 3.3 V)
#    Note: Verify solder bridges JP11 (SCLK) and JP9 (MOSI) are open (CUT) on ZERO7 board.
set_property -dict { PACKAGE_PIN A8  IOSTANDARD LVCMOS33 } [get_ports SPI_SCLK_i]  ;# RP_GPIO11 (Pin 23, SCLK)
set_property -dict { PACKAGE_PIN A6  IOSTANDARD LVCMOS33 } [get_ports SPI_MOSI_i]  ;# RP_GPIO10 (Pin 19, MOSI)
set_property -dict { PACKAGE_PIN A7  IOSTANDARD LVCMOS33 } [get_ports SPI_MISO_o]  ;# RP_GPIO9  (Pin 21, MISO, Tri-State)
set_property -dict { PACKAGE_PIN D9  IOSTANDARD LVCMOS33 } [get_ports SPI_CS_n_i]  ;# RP_GPIO8  (Pin 24, CE0)

# 3. Dedicated Handshake GPIOs on Header J6 (Bank 15 — no LED/SW conflict)
set_property -dict { PACKAGE_PIN C8  IOSTANDARD LVCMOS33 } [get_ports Load_Req_o]  ;# RP_GPIO23 (Pin 16)
set_property -dict { PACKAGE_PIN D8  IOSTANDARD LVCMOS33 } [get_ports Done_o]      ;# RP_GPIO24 (Pin 18)
set_property -dict { PACKAGE_PIN C9  IOSTANDARD LVCMOS33 } [get_ports IRQ_o]       ;# RP_GPIO25 (Pin 22, Load_Req OR Done)

# 4. Onboard Debug Pushbutton & Status LEDs on ZERO7 (Bank 34, 3.3 V)
set_property -dict { PACKAGE_PIN R4  IOSTANDARD LVCMOS33 } [get_ports BTN_RST_i]   ;# GPIO_PSW  (SW1 Reset)
set_property -dict { PACKAGE_PIN R3  IOSTANDARD LVCMOS33 } [get_ports LED_LOCK_o]  ;# GPIO_LED1 (D5: MMCM locked)
set_property -dict { PACKAGE_PIN R2  IOSTANDARD LVCMOS33 } [get_ports LED_DONE_o]  ;# GPIO_LED2 (D6: Inference Done)

# 5. Asynchronous Input False Paths (all guarded internally by 3-FF / 2-FF ASYNC_REG synchronizers)
set_false_path -from [get_ports {SPI_SCLK_i SPI_MOSI_i SPI_CS_n_i BTN_RST_i}]

# 6. Bitstream / Configuration Bank Voltage Settings
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]
