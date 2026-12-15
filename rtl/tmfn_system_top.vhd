--------------------------------------------------------------------------------
-- tmfn_system_top.vhd - Khoi dinh he thong ZERO7 (MMCM 100 MHz + Host Bridge + tmfn_top)
-- Khop 100% bang chan constraints/Zero7_tmfn.xdc (AMD Spartan-7 XC7S25CSGA225-1)
--   - G_SIM_BYPASS_MMCM = false (mac dinh): Dung IP Vivado clk_wiz_0 (20 MHz -> 100 MHz)
--   - G_SIM_BYPASS_MMCM = true            : Mo phong GHDL khong can thu vien UNISIM
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;

entity tmfn_system_top is
  generic (
    G_SIM_BYPASS_MMCM : boolean := false
  );
  port (
    -- Thach anh onboard ZERO7 (20 MHz, B13)
    CLK_20M_i   : in  std_logic;

    -- Giao tiep SPI0 Slave tu Raspberry Pi 5 (Header J6)
    SPI_SCLK_i  : in  std_logic;
    SPI_MOSI_i  : in  std_logic;
    SPI_MISO_o  : out std_logic;
    SPI_CS_n_i  : in  std_logic;

    -- Tin hieu bat tay & ngat tren Header J6
    Load_Req_o  : out std_logic;
    Done_o      : out std_logic;
    IRQ_o       : out std_logic;

    -- Nut nhan Reset & LED trang thai tren board ZERO7 (Bank 34)
    BTN_RST_i   : in  std_logic;
    LED_LOCK_o  : out std_logic;
    LED_DONE_o  : out std_logic
  );
end entity tmfn_system_top;

architecture rtl of tmfn_system_top is

  -- Khai bao IP Vivado Clocking Wizard (tao boi scripts/create_clk_wiz_100m.tcl)
  component clk_wiz_0 is
    port (
      clk_in1  : in  std_logic;
      reset    : in  std_logic;
      clk_out1 : out std_logic;
      locked   : out std_logic
    );
  end component clk_wiz_0;

  signal clk_100m    : std_logic;
  signal mmcm_locked : std_logic;

  -- Dong bo nut nhan Reset vao mien 100 MHz (2-FF ASYNC_REG)
  signal btn_rst_ff  : std_logic_vector(1 downto 0) := (others => '1');
  attribute ASYNC_REG : string;
  attribute ASYNC_REG of btn_rst_ff : signal is "TRUE";

  signal rst_sys     : std_logic;

  -- Day noi giua tmfn_host_bridge va tmfn_top
  signal hb_ext_rst  : std_logic;
  signal core_rst    : std_logic;
  signal hb_start    : std_logic;
  signal hb_ldone    : std_logic;
  signal img_valid   : std_logic;
  signal img_data    : std_logic_vector(63 downto 0);
  signal wgt_valid   : std_logic;
  signal wgt_data    : std_logic_vector(63 downto 0);
  signal prm_valid   : std_logic;
  signal prm_data    : std_logic_vector(71 downto 0);
  signal emb_addr    : std_logic_vector(3 downto 0);
  signal emb_data    : std_logic_vector(63 downto 0);
  signal layer_idx   : std_logic_vector(4 downto 0);
  signal load_req    : std_logic;
  signal done_sig    : std_logic;

begin

  -- 1. Bo tao xung 100 MHz (MMCM tren phan cung / Bypass khi mo phong GHDL)
  gen_mmcm_hw : if not G_SIM_BYPASS_MMCM generate
    u_clk_wiz : clk_wiz_0
      port map (
        clk_in1  => CLK_20M_i,
        reset    => BTN_RST_i,
        clk_out1 => clk_100m,
        locked   => mmcm_locked
      );
  end generate gen_mmcm_hw;

  gen_mmcm_sim : if G_SIM_BYPASS_MMCM generate
    clk_100m    <= CLK_20M_i;
    mmcm_locked <= '1';
  end generate gen_mmcm_sim;

  -- 2. Dong bo hoa nut Reset vao mien 100 MHz
  p_rst_sync : process (clk_100m)
  begin
    if rising_edge(clk_100m) then
      if mmcm_locked = '0' then
        btn_rst_ff <= (others => '1');
      else
        btn_rst_ff <= btn_rst_ff(0) & BTN_RST_i;
      end if;
    end if;
  end process p_rst_sync;

  rst_sys  <= (not mmcm_locked) or btn_rst_ff(1);
  core_rst <= rst_sys or hb_ext_rst;

  -- 3. Cau noi SPI Slave Host Bridge
  u_host_bridge : entity work.tmfn_host_bridge
    port map (
      CLK         => clk_100m,
      RST_SYS_i   => rst_sys,
      SPI_SCLK_i  => SPI_SCLK_i,
      SPI_CS_n_i  => SPI_CS_n_i,
      SPI_MOSI_i  => SPI_MOSI_i,
      SPI_MISO_o  => SPI_MISO_o,
      Ext_RST_o   => hb_ext_rst,
      Start_o     => hb_start,
      Load_Done_o => hb_ldone,
      Img_Valid_o => img_valid,
      Img_Data_o  => img_data,
      Wgt_Valid_o => wgt_valid,
      Wgt_Data_o  => wgt_data,
      Prm_Valid_o => prm_valid,
      Prm_Data_o  => prm_data,
      Emb_Addr_o  => emb_addr,
      Emb_i       => emb_data,
      Layer_Idx_i => layer_idx,
      Load_Req_i  => load_req,
      Done_i      => done_sig,
      IRQ_o       => IRQ_o
    );

  -- 4. Loi tang toc TinyMobileFaceNet-S2D Accelerator (8 PE + 2 Post-Proc = 10 DSP)
  u_tmfn_core : entity work.tmfn_top
    port map (
      CLK         => clk_100m,
      Ext_RST_i   => core_rst,
      Start_i     => hb_start,
      Load_Done_i => hb_ldone,
      Img_Valid_i => img_valid,
      Img_Data_i  => img_data,
      Wgt_Valid_i => wgt_valid,
      Wgt_Data_i  => wgt_data,
      Prm_Valid_i => prm_valid,
      Prm_Data_i  => prm_data,
      Emb_Addr_i  => emb_addr,
      Emb_o       => emb_data,
      Layer_Idx_o => layer_idx,
      Load_Req_o  => load_req,
      Done_o      => done_sig
    );

  -- 5. Ngo ra bat tay & LED debug tren board ZERO7
  Load_Req_o <= load_req;
  Done_o     <= done_sig;
  LED_LOCK_o <= mmcm_locked;
  LED_DONE_o <= done_sig;

end architecture rtl;
