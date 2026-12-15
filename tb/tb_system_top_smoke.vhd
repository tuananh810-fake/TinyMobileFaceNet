--------------------------------------------------------------------------------
-- tb_system_top_smoke.vhd - Kiem thu tich hop SPI <-> tmfn_host_bridge <-> tmfn_top
-- Xac thuc bat tay that qua chan vat ly board ZERO7 (G_SIM_BYPASS_MMCM => true):
--   1) Nha BTN_RST_i -> LED_LOCK_o = '1', Done_o = '0'
--   2) Gui CMD_SOFT_RST (0x01) + CMD_START (0x03) qua SPI Mode 0 @ 10 MHz
--   3) Kiem tra loi tmfn_top keo Load_Req_o = '1' & IRQ_o = '1' (xin nap tang L01)
--   4) Doc CMD_READ_STATUS (0x04) qua SPI -> dung 0x60 (Load_Req=1, Start=1, Layer=0)
--   5) Gui CMD_LOAD_DONE (0x07) -> xung 80 ns di qua 2-FF CDC cua tmfn_top -> ha Load_Req_o
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;

entity tb_system_top_smoke is
end entity tb_system_top_smoke;

architecture sim of tb_system_top_smoke is

  constant C_CLK_PERIOD : time := 10 ns; -- 100 MHz (bypass MMCM)
  constant C_SCLK_HALF  : time := 50 ns; -- 10 MHz SPI

  signal CLK_20M_i  : std_logic := '0';
  signal SPI_SCLK_i : std_logic := '0';
  signal SPI_MOSI_i : std_logic := '0';
  signal SPI_MISO_o : std_logic;
  signal SPI_CS_n_i : std_logic := '1';
  signal Load_Req_o : std_logic;
  signal Done_o     : std_logic;
  signal IRQ_o      : std_logic;
  signal BTN_RST_i  : std_logic := '1';
  signal LED_LOCK_o : std_logic;
  signal LED_DONE_o : std_logic;

  signal sim_done   : boolean := false;

begin

  p_clk : process
  begin
    while not sim_done loop
      CLK_20M_i <= '0';
      wait for C_CLK_PERIOD / 2;
      CLK_20M_i <= '1';
      wait for C_CLK_PERIOD / 2;
    end loop;
    wait;
  end process p_clk;

  dut : entity work.tmfn_system_top
    generic map (
      G_SIM_BYPASS_MMCM => true
    )
    port map (
      CLK_20M_i  => CLK_20M_i,
      SPI_SCLK_i => SPI_SCLK_i,
      SPI_MOSI_i => SPI_MOSI_i,
      SPI_MISO_o => SPI_MISO_o,
      SPI_CS_n_i => SPI_CS_n_i,
      Load_Req_o => Load_Req_o,
      Done_o     => Done_o,
      IRQ_o      => IRQ_o,
      BTN_RST_i  => BTN_RST_i,
      LED_LOCK_o => LED_LOCK_o,
      LED_DONE_o => LED_DONE_o
    );

  p_stim : process
    procedure spi_xfer_byte(
      constant tx_b : in  std_logic_vector(7 downto 0);
      variable rx_b : out std_logic_vector(7 downto 0)
    ) is
      variable v_rx : std_logic_vector(7 downto 0) := (others => '0');
    begin
      for b in 7 downto 0 loop
        SPI_MOSI_i <= tx_b(b);
        SPI_SCLK_i <= '0';
        wait for C_SCLK_HALF;
        SPI_SCLK_i <= '1';
        v_rx(b) := SPI_MISO_o;
        wait for C_SCLK_HALF;
      end loop;
      SPI_SCLK_i <= '0';
      rx_b := v_rx;
    end procedure spi_xfer_byte;

    variable v_rx : std_logic_vector(7 downto 0);
  begin
    -- 1) Giu Reset he thong 100 ns roi nha
    BTN_RST_i <= '1';
    wait for 100 ns;
    BTN_RST_i <= '0';
    wait for 100 ns;

    assert LED_LOCK_o = '1' report "FAIL: LED_LOCK_o /= '1'" severity failure;
    assert Done_o = '0' report "FAIL: Done_o phai = '0' sau reset" severity failure;

    -- 2) Gui CMD_SOFT_RST (0x01)
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"01", v_rx);
    wait for 150 ns;
    SPI_CS_n_i <= '1';
    wait for 100 ns;

    -- 3) Gui CMD_START (0x03) -> kich hoat tmfn_top chuyen sang cho nap trong so L01
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"03", v_rx);
    wait for 150 ns;
    SPI_CS_n_i <= '1';
    wait for 200 ns;

    assert Load_Req_o = '1'
      report "FAIL: tmfn_top khong keo Load_Req_o = '1' sau CMD_START" severity failure;
    assert IRQ_o = '1'
      report "FAIL: IRQ_o phai = '1' khi Load_Req_o = '1'" severity failure;

    -- 4) Doc CMD_READ_STATUS (0x04) qua SPI -> phai ra 0x60 (Done=0, Load_Req=1, Start=1, Layer=0)
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"04", v_rx);
    wait for 60 ns;
    spi_xfer_byte(x"00", v_rx);
    SPI_CS_n_i <= '1';
    wait for 80 ns;

    assert v_rx = x"60"
      report "FAIL: CMD_READ_STATUS khong khop 0x60" severity failure;

    -- 5) Gui CMD_LOAD_DONE (0x07) -> xung 80 ns bat tay mo tang L01 -> Load_Req_o ha xuong '0'
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"07", v_rx);
    wait for 200 ns;
    SPI_CS_n_i <= '1';
    wait for 200 ns;

    assert Load_Req_o = '0'
      report "FAIL: tmfn_top khong ha Load_Req_o sau CMD_LOAD_DONE" severity failure;

    report "PASS SYSTEM INTEGRATION SMOKE: SPI <-> tmfn_host_bridge <-> tmfn_top handshake verified!";
    sim_done <= true;
    wait;
  end process p_stim;

end architecture sim;
