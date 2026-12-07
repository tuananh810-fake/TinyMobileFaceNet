## =============================================================================
## xc7s25_100mhz.xdc - Rang buoc dinh thoi 100 MHz cho AMD Spartan-7 XC7S25CSGA225-1
## Muc tieu: TinyMobileFaceNet-S2D Accelerator V2 (10 DSP48E1, 18.0 RAMB36E1)
## =============================================================================

# 1. Xung nhip he thong dong bo 100 MHz (T_clk = 10.000 ns)
create_clock -period 10.000 -name sys_clk [get_ports CLK]

# 2. Cat duong dinh thoi bat dong bo cho 3 tin hieu CDC 1-bit tu Host (da co 2-FF ASYNC_REG="TRUE")
set_false_path -from [get_ports {Ext_RST_i Start_i Load_Done_i}]

# 3. Luu y trien khai Out-of-Context (OOC) cho loi Core-Level IP Wrapper (280-bit internal bus):
#    Khi tong hop rieng tmfn_top (chua gan Host Bridge SPI/QSPI ra chan goi CSGA225),
#    chay lenh: synth_design -top tmfn_top -part xc7s25csga225-1 -mode out_of_context
