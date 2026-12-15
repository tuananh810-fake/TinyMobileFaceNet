# ==============================================================================
# create_clk_wiz_100m.tcl — Vivado Tcl Script for ZERO7 Spartan-7 XC7S25CSGA225-1
# Tao IP Clocking Wizard (clk_wiz_0): 20 MHz (Pin B13) -> 100.000 MHz (MMCM)
# Cach chay trong Vivado Tcl Console:
#   source scripts/create_clk_wiz_100m.tcl
# ==============================================================================

set part_name "xc7s25csga225-1"
set ip_name   "clk_wiz_0"

if {[llength [get_ips -quiet $ip_name]] > 0} {
  puts "INFO: IP $ip_name da ton tai, dang xoa de tao lai sach..."
  remove_files [get_files ${ip_name}.xci]
}

create_ip -name clk_wiz -vendor xilinx.com -library ip -module_name $ip_name

set_property -dict [list \
  CONFIG.PRIMITIVE {MMCM} \
  CONFIG.PRIM_SOURCE {Single_ended_clock_capable_pin} \
  CONFIG.PRIM_IN_FREQ {20.000} \
  CONFIG.CLKOUT1_USED {true} \
  CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {100.000} \
  CONFIG.USE_LOCKED {true} \
  CONFIG.USE_RESET {true} \
  CONFIG.RESET_TYPE {ACTIVE_HIGH} \
  CONFIG.JITTER_SEL {No_Jitter} \
] [get_ips $ip_name]

generate_target all [get_ips $ip_name]
puts "OK: Da tao thanh cong IP $ip_name (20 MHz -> 100 MHz, MMCM) cho $part_name."
