--------------------------------------------------------------------------------
-- tb_host_bridge.vhd - Testbench tu kiem tra day du cho tmfn_host_bridge (GHDL/Vivado)
-- Kiem chung tat ca 9 Opcode SPI Mode 0 o SCLK = 10 MHz (bat dong bo voi CLK = 100 MHz):
--   T1. Tri-state MISO ('Z') khi CS_n = '1'
--   T2. CMD_SOFT_RST (0x01) -> do do rong xung Ext_RST_o == 8 chu ky (80 ns)
--   T3. CMD_WRITE_IMG (0x02) -> goi 2 tu 64-bit (16 byte) little-endian -> 2 xung Img_Valid_o
--   T4. CMD_WRITE_WGT (0x05) -> goi 2 tu 64-bit (16 byte) -> 2 xung Wgt_Valid_o
--   T5. CMD_WRITE_PRM (0x06) -> goi 2 tu 72-bit (18 byte) -> 2 xung Prm_Valid_o
--   T6. CMD_START (0x03) & CMD_CLEAR_START (0x09) + CMD_READ_STATUS (0x04) & IRQ_o
--   T7. CMD_LOAD_DONE (0x07) -> do do rong xung Load_Done_o == 8 chu ky (80 ns)
--   T8. CMD_READ_EMB (0x08) -> doc 16 tu 64-bit (128 byte) + 1 dummy byte -> 0/128 byte lech
--   T9. Cat CS_n dot ngot giua chung -> hoi phuc sach ve HB_IDLE & lenh ke tiep van dung
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tb_host_bridge is
end entity tb_host_bridge;

architecture sim of tb_host_bridge is

  constant C_CLK_PERIOD  : time := 10 ns;  -- 100 MHz
  constant C_SCLK_HALF   : time := 50 ns;  -- 10 MHz SPI Mode 0

  signal CLK         : std_logic := '0';
  signal RST_SYS_i   : std_logic := '1';
  signal SPI_SCLK_i  : std_logic := '0';
  signal SPI_CS_n_i  : std_logic := '1';
  signal SPI_MOSI_i  : std_logic := '0';
  signal SPI_MISO_o  : std_logic;

  signal Ext_RST_o   : std_logic;
  signal Start_o     : std_logic;
  signal Load_Done_o : std_logic;
  signal Img_Valid_o : std_logic;
  signal Img_Data_o  : std_logic_vector(63 downto 0);
  signal Wgt_Valid_o : std_logic;
  signal Wgt_Data_o  : std_logic_vector(63 downto 0);
  signal Prm_Valid_o : std_logic;
  signal Prm_Data_o  : std_logic_vector(71 downto 0);

  signal Emb_Addr_o  : std_logic_vector(3 downto 0);
  signal Emb_i       : std_logic_vector(63 downto 0) := (others => '0');
  signal Layer_Idx_i : std_logic_vector(4 downto 0)  := (others => '0');
  signal Load_Req_i  : std_logic := '0';
  signal Done_i      : std_logic := '0';
  signal IRQ_o       : std_logic;

  signal sim_done    : boolean := false;

  -- Bo dem & luu vet tin hieu tu DUT
  type t_word64_arr is array (0 to 15) of std_logic_vector(63 downto 0);
  type t_word72_arr is array (0 to 3)  of std_logic_vector(71 downto 0);

  signal emb_rom      : t_word64_arr := (
    0  => x"0807060504030201",
    1  => x"1817161514131211",
    2  => x"2827262524232221",
    3  => x"3837363534333231",
    4  => x"4847464544434241",
    5  => x"5857565554535251",
    6  => x"6867666564636261",
    7  => x"7877767574737271",
    8  => x"8887868584838281",
    9  => x"9897969594939291",
    10 => x"A8A7A6A5A4A3A2A1",
    11 => x"B8B7B6B5B4B3B2B1",
    12 => x"C8C7C6C5C4C3C2C1",
    13 => x"D8D7D6D5D4D3D2D1",
    14 => x"E8E7E6E5E4E3E2E1",
    15 => x"F8F7F6F5F4F3F2F1"
  );

  signal cap_img      : t_word64_arr := (others => (others => '0'));
  signal cap_img_cnt  : integer := 0;
  signal cap_wgt      : t_word64_arr := (others => (others => '0'));
  signal cap_wgt_cnt  : integer := 0;
  signal cap_prm      : t_word72_arr := (others => (others => '0'));
  signal cap_prm_cnt  : integer := 0;
  signal rst_pulses   : integer := 0;
  signal ldone_pulses : integer := 0;

begin

  -- Xung nhip 100 MHz
  p_clk : process
  begin
    while not sim_done loop
      CLK <= '0';
      wait for C_CLK_PERIOD / 2;
      CLK <= '1';
      wait for C_CLK_PERIOD / 2;
    end loop;
    wait;
  end process p_clk;

  -- Bo nho Embedding gia lap (doc to hop nhu Emb_Out_Buf trong tmfn_top)
  Emb_i <= emb_rom(to_integer(unsigned(Emb_Addr_o)));

  -- Instance DUT
  uut : entity work.tmfn_host_bridge
    port map (
      CLK         => CLK,
      RST_SYS_i   => RST_SYS_i,
      SPI_SCLK_i  => SPI_SCLK_i,
      SPI_CS_n_i  => SPI_CS_n_i,
      SPI_MOSI_i  => SPI_MOSI_i,
      SPI_MISO_o  => SPI_MISO_o,
      Ext_RST_o   => Ext_RST_o,
      Start_o     => Start_o,
      Load_Done_o => Load_Done_o,
      Img_Valid_o => Img_Valid_o,
      Img_Data_o  => Img_Data_o,
      Wgt_Valid_o => Wgt_Valid_o,
      Wgt_Data_o  => Wgt_Data_o,
      Prm_Valid_o => Prm_Valid_o,
      Prm_Data_o  => Prm_Data_o,
      Emb_Addr_o  => Emb_Addr_o,
      Emb_i       => Emb_i,
      Layer_Idx_i => Layer_Idx_i,
      Load_Req_i  => Load_Req_i,
      Done_i      => Done_i,
      IRQ_o       => IRQ_o
    );

  -- Bo giam sat dong bo 100 MHz (ghi lai Valid & do rong xung pulse stretcher)
  p_monitor : process (CLK)
  begin
    if rising_edge(CLK) then
      if RST_SYS_i = '0' then
        if Ext_RST_o = '1' then
          rst_pulses <= rst_pulses + 1;
        end if;
        if Load_Done_o = '1' then
          ldone_pulses <= ldone_pulses + 1;
        end if;
        if Img_Valid_o = '1' then
          cap_img(cap_img_cnt) <= Img_Data_o;
          cap_img_cnt <= cap_img_cnt + 1;
        end if;
        if Wgt_Valid_o = '1' then
          cap_wgt(cap_wgt_cnt) <= Wgt_Data_o;
          cap_wgt_cnt <= cap_wgt_cnt + 1;
        end if;
        if Prm_Valid_o = '1' then
          cap_prm(cap_prm_cnt) <= Prm_Data_o;
          cap_prm_cnt <= cap_prm_cnt + 1;
        end if;
      end if;
    end if;
  end process p_monitor;

  -- Kich ban kiem thu SPI Master Mode 0 (co do lech pha bat dong bo 3 ns)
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

    variable v_rx       : std_logic_vector(7 downto 0);
    variable v_exp_byte : std_logic_vector(7 downto 0);
    variable v_word64   : std_logic_vector(63 downto 0);
    variable v_word72   : std_logic_vector(71 downto 0);
    variable v_err_cnt  : integer := 0;
  begin
    -- Reset he thong
    RST_SYS_i  <= '1';
    SPI_CS_n_i <= '1';
    SPI_SCLK_i <= '0';
    SPI_MOSI_i <= '0';
    wait for 50 ns;
    RST_SYS_i  <= '0';
    wait for 33 ns; -- co tinh tao lech pha bat dong bo 3 ns

    -- T1: MISO phai la 'Z' khi CS_n = '1'
    assert SPI_MISO_o = 'Z'
      report "FAIL T1: SPI_MISO_o khong phai 'Z' khi CS_n = '1'" severity failure;

    -- T2: CMD_SOFT_RST (0x01) -> Ext_RST_o phai dai dung 8 chu ky (80 ns)
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"01", v_rx);
    wait for 150 ns;
    SPI_CS_n_i <= '1';
    wait for 80 ns;
    assert rst_pulses = 8
      report "FAIL T2: Ext_RST_o pulse width /= 8 clks (" & integer'image(rst_pulses) & ")"
      severity failure;

    -- T3: CMD_WRITE_IMG (0x02) -> 2 tu 64-bit
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"02", v_rx);
    v_word64 := x"8877665544332211";
    for i in 0 to 7 loop
      spi_xfer_byte(v_word64(i * 8 + 7 downto i * 8), v_rx);
    end loop;
    v_word64 := x"FFEEDDCCBBAA9900";
    for i in 0 to 7 loop
      spi_xfer_byte(v_word64(i * 8 + 7 downto i * 8), v_rx);
    end loop;
    wait for 80 ns;
    SPI_CS_n_i <= '1';
    wait for 80 ns;
    assert cap_img_cnt = 2
      report "FAIL T3: cap_img_cnt /= 2" severity failure;
    assert cap_img(0) = x"8877665544332211" and cap_img(1) = x"FFEEDDCCBBAA9900"
      report "FAIL T3: Img_Data_o mismatch" severity failure;

    -- T4: CMD_WRITE_WGT (0x05) -> 2 tu 64-bit
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"05", v_rx);
    v_word64 := x"CAFEBABE12345678";
    for i in 0 to 7 loop
      spi_xfer_byte(v_word64(i * 8 + 7 downto i * 8), v_rx);
    end loop;
    v_word64 := x"0123456789ABCDEF";
    for i in 0 to 7 loop
      spi_xfer_byte(v_word64(i * 8 + 7 downto i * 8), v_rx);
    end loop;
    wait for 80 ns;
    SPI_CS_n_i <= '1';
    wait for 80 ns;
    assert cap_wgt_cnt = 2
      report "FAIL T4: cap_wgt_cnt /= 2" severity failure;
    assert cap_wgt(0) = x"CAFEBABE12345678" and cap_wgt(1) = x"0123456789ABCDEF"
      report "FAIL T4: Wgt_Data_o mismatch" severity failure;

    -- T5: CMD_WRITE_PRM (0x06) -> 2 tu 72-bit (9 byte moi tu)
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"06", v_rx);
    v_word72 := x"AA" & x"1122334455667788";
    for i in 0 to 8 loop
      spi_xfer_byte(v_word72(i * 8 + 7 downto i * 8), v_rx);
    end loop;
    v_word72 := x"55" & x"99AABBCCDDEEFF01";
    for i in 0 to 8 loop
      spi_xfer_byte(v_word72(i * 8 + 7 downto i * 8), v_rx);
    end loop;
    wait for 80 ns;
    SPI_CS_n_i <= '1';
    wait for 80 ns;
    assert cap_prm_cnt = 2
      report "FAIL T5: cap_prm_cnt /= 2" severity failure;
    assert cap_prm(0) = (x"AA" & x"1122334455667788")
       and cap_prm(1) = (x"55" & x"99AABBCCDDEEFF01")
      report "FAIL T5: Prm_Data_o mismatch" severity failure;

    -- T6: CMD_START (0x03) + CMD_READ_STATUS (0x04) + IRQ_o + CMD_CLEAR_START (0x09)
    Done_i      <= '1';
    Load_Req_i  <= '0';
    Layer_Idx_i <= "10001"; -- Layer 17 (L18)
    wait for 20 ns;
    assert IRQ_o = '1' report "FAIL T6: IRQ_o phai = '1' khi Done_i = '1'" severity failure;

    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"03", v_rx); -- CMD_START
    wait for 80 ns;
    SPI_CS_n_i <= '1';
    wait for 80 ns;
    assert Start_o = '1' report "FAIL T6: Start_o /= '1'" severity failure;

    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"04", v_rx); -- CMD_READ_STATUS
    wait for 60 ns;             -- cho HB_DECODE nap Status_8b truoc Byte 1
    spi_xfer_byte(x"00", v_rx);
    SPI_CS_n_i <= '1';
    wait for 80 ns;
    -- Ky vong: Done(1) & Load_Req(0) & Start(1) & Layer(10001) = "10110001" = x"B1"
    assert v_rx = x"B1"
      report "FAIL T6: CMD_READ_STATUS mismatch (expected 0xB1)" severity failure;

    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"09", v_rx); -- CMD_CLEAR_START
    wait for 80 ns;
    SPI_CS_n_i <= '1';
    wait for 80 ns;
    assert Start_o = '0' report "FAIL T6: Start_o /= '0' after CLEAR_START" severity failure;

    -- T7: CMD_LOAD_DONE (0x07) -> Load_Done_o phai dai dung 8 chu ky (80 ns)
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"07", v_rx);
    wait for 150 ns;
    SPI_CS_n_i <= '1';
    wait for 80 ns;
    assert ldone_pulses = 8
      report "FAIL T7: Load_Done_o pulse width /= 8 clks (" & integer'image(ldone_pulses) & ")"
      severity failure;

    -- T8: CMD_READ_EMB (0x08) -> 1 byte dummy + 128 byte embedding bit-exact
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"08", v_rx); -- Opcode
    spi_xfer_byte(x"00", v_rx); -- 1 Dummy byte (cho pre-fetch word 0)
    for w in 0 to 15 loop
      for b in 0 to 7 loop
        spi_xfer_byte(x"00", v_rx);
        v_exp_byte := emb_rom(w)(b * 8 + 7 downto b * 8);
        if v_rx /= v_exp_byte then
          v_err_cnt := v_err_cnt + 1;
        end if;
      end loop;
    end loop;
    SPI_CS_n_i <= '1';
    wait for 80 ns;
    assert v_err_cnt = 0
      report "FAIL T8: Embedding mismatch count = " & integer'image(v_err_cnt)
      severity failure;
    assert SPI_MISO_o = 'Z'
      report "FAIL T8: SPI_MISO_o khong tra ve 'Z' sau khi CS_n len '1'" severity failure;

    -- T9: Cat CS_n giua chung khi dang stream (chi gui 3 byte) -> kiem tra phuc hoi sach
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"02", v_rx);
    spi_xfer_byte(x"AA", v_rx);
    spi_xfer_byte(x"BB", v_rx);
    SPI_CS_n_i <= '1'; -- Abort dot ngot!
    wait for 80 ns;
    assert cap_img_cnt = 2
      report "FAIL T9: Khong duoc phat Img_Valid_o khi CS_n abort som" severity failure;

    -- Lenh ke tiep (CMD_START) van phai hoat dong binh thuong
    SPI_CS_n_i <= '0';
    wait for 60 ns;
    spi_xfer_byte(x"03", v_rx);
    wait for 80 ns;
    SPI_CS_n_i <= '1';
    wait for 80 ns;
    assert Start_o = '1'
      report "FAIL T9: Khong hoi phuc sau CS_n abort" severity failure;

    report "PASS ALL 9 TESTS (T1..T9): tmfn_host_bridge bit-exact & 0/128 embedding errors!";
    sim_done <= true;
    wait;
  end process p_stim;

end architecture sim;
