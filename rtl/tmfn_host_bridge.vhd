--------------------------------------------------------------------------------
-- tmfn_host_bridge.vhd - Bo cau noi SPI Slave 1-bit (Raspberry Pi 5 <-> tmfn_top)
-- Kien truc: 12-State FSMD + 3-FF CDC Synchronizer + 72-bit Shared Packer
--            + 64-bit Embedding Serializer (Pre-fetch) + 8-clk Pulse Stretcher
-- Phan cung: AMD Spartan-7 XC7S25CSGA225-1 @ 100 MHz (0 BRAM, 0 DSP, ~260 FF)
-- Tuong thich: VHDL-93 / VHDL-2008 (AMD Vivado & GHDL)
-- Doi chieu 1-doi-1 voi mo hinh Python: sim/verify_host_bridge_fsmd.py
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tmfn_host_bridge is
  port (
    CLK          : in  std_logic; -- Xung nhip he thong 100 MHz (tu MMCM)
    RST_SYS_i    : in  std_logic; -- Reset dong bo he thong (active-high)

    -- Giao tiep SPI0 Slave Mode 0 (CPOL=0, CPHA=0) tu Raspberry Pi 5 (Header J6)
    SPI_SCLK_i   : in  std_logic;
    SPI_CS_n_i   : in  std_logic;
    SPI_MOSI_i   : in  std_logic;
    SPI_MISO_o   : out std_logic; -- Tri-state 'Z' khi CS_n='1' hoac khong doc

    -- Tin hieu dieu khien va luong du lieu day vao loi tmfn_top
    Ext_RST_o    : out std_logic; -- Xung keo dai 8 chu ky (80 ns @ 100 MHz)
    Start_o      : out std_logic; -- Muc logic giu on dinh (CMD_START / CLEAR)
    Load_Done_o  : out std_logic; -- Xung keo dai 8 chu ky (80 ns @ 100 MHz)
    Img_Valid_o  : out std_logic; -- Xung 1 chu ky dong bo cung Img_Data_o
    Img_Data_o   : out std_logic_vector(63 downto 0);
    Wgt_Valid_o  : out std_logic; -- Xung 1 chu ky dong bo cung Wgt_Data_o
    Wgt_Data_o   : out std_logic_vector(63 downto 0);
    Prm_Valid_o  : out std_logic; -- Xung 1 chu ky dong bo cung Prm_Data_o
    Prm_Data_o   : out std_logic_vector(71 downto 0);

    -- Tin hieu doc Embedding & Trang thai tu loi tmfn_top
    Emb_Addr_o   : out std_logic_vector(3 downto 0);
    Emb_i        : in  std_logic_vector(63 downto 0);
    Layer_Idx_i  : in  std_logic_vector(4 downto 0);
    Load_Req_i   : in  std_logic;
    Done_i       : in  std_logic;

    -- Tin hieu ngat gom (Load_Req OR Done) gui ve GPIO25 Raspberry Pi 5
    IRQ_o        : out std_logic
  );
end entity tmfn_host_bridge;

architecture rtl of tmfn_host_bridge is

  -- 9 Opcode SPI chuan hoa khop 100% voi sim/verify_host_bridge_fsmd.py
  constant C_CMD_SOFT_RST    : std_logic_vector(7 downto 0) := x"01";
  constant C_CMD_WRITE_IMG   : std_logic_vector(7 downto 0) := x"02";
  constant C_CMD_START       : std_logic_vector(7 downto 0) := x"03";
  constant C_CMD_READ_STATUS : std_logic_vector(7 downto 0) := x"04";
  constant C_CMD_WRITE_WGT   : std_logic_vector(7 downto 0) := x"05";
  constant C_CMD_WRITE_PRM   : std_logic_vector(7 downto 0) := x"06";
  constant C_CMD_LOAD_DONE   : std_logic_vector(7 downto 0) := x"07";
  constant C_CMD_READ_EMB    : std_logic_vector(7 downto 0) := x"08";
  constant C_CMD_CLEAR_START : std_logic_vector(7 downto 0) := x"09";

  -- 12 trang thai FSM ("0000" .. "1011")
  type t_hb_state is (
    HB_IDLE,         -- 0000
    HB_RX_OPCODE,    -- 0001
    HB_DECODE,       -- 0010
    HB_PULSE_RST,    -- 0011
    HB_SET_START,    -- 0100
    HB_PULSE_LDONE,  -- 0101
    HB_TX_STATUS,    -- 0110
    HB_STREAM_64B,   -- 0111
    HB_STREAM_72B,   -- 1000
    HB_TX_EMB_DUMMY, -- 1001
    HB_TX_EMB_DATA,  -- 1010
    HB_WAIT_CS_HI    -- 1011
  );

  signal state, n_state : t_hb_state := HB_IDLE;

  -- Khoi 1: Bo dong bo CDC 3-FF (ASYNC_REG dat sat nhau tren slice Spartan-7)
  signal sclk_ff : std_logic_vector(2 downto 0) := (others => '0');
  signal cs_ff   : std_logic_vector(2 downto 0) := (others => '1');
  signal mosi_ff : std_logic_vector(1 downto 0) := (others => '0');

  attribute ASYNC_REG : string;
  attribute ASYNC_REG of sclk_ff : signal is "TRUE";
  attribute ASYNC_REG of cs_ff   : signal is "TRUE";
  attribute ASYNC_REG of mosi_ff : signal is "TRUE";

  signal cs_sync    : std_logic;
  signal mosi_sync  : std_logic;
  signal sclk_rise  : std_logic;
  signal sclk_fall  : std_logic;

  -- Khoi 2: SPI Byte Shift Engine
  signal rx_shreg, n_rx_shreg : std_logic_vector(7 downto 0) := (others => '0');
  signal bit_cnt,  n_bit_cnt  : unsigned(2 downto 0) := (others => '0');
  signal tx_shreg, n_tx_shreg : std_logic_vector(7 downto 0) := (others => '0');
  signal miso_oe,  n_miso_oe  : std_logic := '0';

  -- Khoi 3: Opcode Reg
  signal opcode_r, n_opcode_r : std_logic_vector(7 downto 0) := (others => '0');

  -- Khoi 4: 72-bit Shared Deserializer / Packer (0 BRAM, 0 FIFO)
  signal pack_reg,    n_pack_reg    : std_logic_vector(71 downto 0) := (others => '0');
  signal img_valid_r, n_img_valid_r : std_logic := '0';
  signal wgt_valid_r, n_wgt_valid_r : std_logic := '0';
  signal prm_valid_r, n_prm_valid_r : std_logic := '0';

  -- Khoi 5: 64-bit Embedding Serializer & Pre-fetch Address
  signal tx_word_r,  n_tx_word_r  : std_logic_vector(63 downto 0) := (others => '0');
  signal emb_addr_r, n_emb_addr_r : unsigned(3 downto 0) := (others => '0');

  -- Khoi 6: Counters & 8-Cycle Pulse Stretcher (80 ns @ 100 MHz)
  signal byte_cnt,  n_byte_cnt  : unsigned(3 downto 0) := (others => '0');
  signal pulse_cnt, n_pulse_cnt : unsigned(2 downto 0) := (others => '0');
  signal start_r,   n_start_r   : std_logic := '0';
  signal ext_rst_r, n_ext_rst_r : std_logic := '0';
  signal ldone_r,   n_ldone_r   : std_logic := '0';

begin

  -- Tin hieu dong bo & phat hien canh SPI
  cs_sync   <= cs_ff(1);
  mosi_sync <= mosi_ff(1);
  sclk_rise <= '1' when (sclk_ff(2) = '0' and sclk_ff(1) = '1') else '0';
  sclk_fall <= '1' when (sclk_ff(2) = '1' and sclk_ff(1) = '0') else '0';

  -- Gan ngo ra truc tiep tu thanh ghi (khong glitch, duong gang ngan)
  SPI_MISO_o  <= tx_shreg(7) when (cs_sync = '0' and miso_oe = '1') else 'Z';
  Ext_RST_o   <= ext_rst_r;
  Start_o     <= start_r;
  Load_Done_o <= ldone_r;
  Img_Valid_o <= img_valid_r;
  Img_Data_o  <= pack_reg(63 downto 0);
  Wgt_Valid_o <= wgt_valid_r;
  Wgt_Data_o  <= pack_reg(63 downto 0);
  Prm_Valid_o <= prm_valid_r;
  Prm_Data_o  <= pack_reg;
  Emb_Addr_o  <= std_logic_vector(emb_addr_r);
  IRQ_o       <= Load_Req_i or Done_i;

  ------------------------------------------------------------------------------
  -- Process 1: To hop trang thai ke tiep & Datapath Next-State (0 Latch)
  ------------------------------------------------------------------------------
  p_comb : process (
    state, cs_sync, mosi_sync, sclk_rise, sclk_fall,
    rx_shreg, bit_cnt, tx_shreg, opcode_r, pack_reg,
    tx_word_r, emb_addr_r, byte_cnt, pulse_cnt, start_r,
    Emb_i, Layer_Idx_i, Load_Req_i, Done_i
  )
    variable v_rx_byte_comb : std_logic_vector(7 downto 0);
    variable v_rx_byte_done : std_logic;
    variable v_status_byte  : std_logic_vector(7 downto 0);
    variable v_byte_idx     : integer range 0 to 8;
    variable v_next_b       : integer range 0 to 7;
  begin
    v_rx_byte_comb := rx_shreg(6 downto 0) & mosi_sync;
    if (sclk_rise = '1' and bit_cnt = "111") then
      v_rx_byte_done := '1';
    else
      v_rx_byte_done := '0';
    end if;

    v_status_byte := Done_i & Load_Req_i & start_r & Layer_Idx_i;

    -- Gia tri mac dinh cho tat ca thanh ghi (dam bao 0 Latch)
    n_state       <= state;
    n_rx_shreg    <= rx_shreg;
    n_bit_cnt     <= bit_cnt;
    n_tx_shreg    <= tx_shreg;
    n_miso_oe     <= '0';
    n_opcode_r    <= opcode_r;
    n_pack_reg    <= pack_reg;
    n_img_valid_r <= '0';
    n_wgt_valid_r <= '0';
    n_prm_valid_r <= '0';
    n_tx_word_r   <= tx_word_r;
    n_emb_addr_r  <= emb_addr_r;
    n_byte_cnt    <= byte_cnt;
    n_pulse_cnt   <= pulse_cnt;
    n_start_r     <= start_r;
    n_ext_rst_r   <= '0';
    n_ldone_r     <= '0';

    case state is
      when HB_IDLE =>
        n_bit_cnt    <= (others => '0');
        n_byte_cnt   <= (others => '0');
        n_pulse_cnt  <= (others => '0');
        n_emb_addr_r <= (others => '0');
        n_miso_oe    <= '0';
        if cs_sync = '0' then
          n_state <= HB_RX_OPCODE;
        end if;

      when HB_RX_OPCODE =>
        if cs_sync = '1' then
          n_state <= HB_IDLE;
        else
          if sclk_rise = '1' then
            n_rx_shreg <= v_rx_byte_comb;
            n_bit_cnt  <= bit_cnt + 1;
          end if;
          if v_rx_byte_done = '1' then
            n_opcode_r <= v_rx_byte_comb;
            n_byte_cnt <= (others => '0');
            n_state    <= HB_DECODE;
          end if;
        end if;

      when HB_DECODE =>
        n_pulse_cnt <= (others => '0');
        n_byte_cnt  <= (others => '0');
        if cs_sync = '1' then
          n_state <= HB_IDLE;
        else
          if opcode_r = C_CMD_SOFT_RST then
            n_state <= HB_PULSE_RST;
          elsif (opcode_r = C_CMD_START or opcode_r = C_CMD_CLEAR_START) then
            n_state <= HB_SET_START;
          elsif opcode_r = C_CMD_LOAD_DONE then
            n_state <= HB_PULSE_LDONE;
          elsif opcode_r = C_CMD_READ_STATUS then
            n_tx_shreg <= v_status_byte;
            n_miso_oe  <= '1';
            n_state    <= HB_TX_STATUS;
          elsif (opcode_r = C_CMD_WRITE_IMG or opcode_r = C_CMD_WRITE_WGT) then
            n_state <= HB_STREAM_64B;
          elsif opcode_r = C_CMD_WRITE_PRM then
            n_state <= HB_STREAM_72B;
          elsif opcode_r = C_CMD_READ_EMB then
            n_emb_addr_r <= (others => '0');
            n_state      <= HB_TX_EMB_DUMMY;
          else
            n_state <= HB_WAIT_CS_HI;
          end if;
        end if;

      when HB_PULSE_RST =>
        n_ext_rst_r <= '1';
        n_start_r   <= '0';
        if pulse_cnt < 7 then
          n_pulse_cnt <= pulse_cnt + 1;
        else
          n_state <= HB_WAIT_CS_HI;
        end if;

      when HB_SET_START =>
        if opcode_r = C_CMD_START then
          n_start_r <= '1';
        else
          n_start_r <= '0';
        end if;
        n_state <= HB_WAIT_CS_HI;

      when HB_PULSE_LDONE =>
        n_ldone_r <= '1';
        if pulse_cnt < 7 then
          n_pulse_cnt <= pulse_cnt + 1;
        else
          n_state <= HB_WAIT_CS_HI;
        end if;

      when HB_TX_STATUS =>
        if cs_sync = '1' then
          n_state   <= HB_IDLE;
          n_miso_oe <= '0';
        else
          n_miso_oe <= '1';
          if sclk_rise = '1' then
            n_bit_cnt <= bit_cnt + 1;
          end if;
          if (sclk_fall = '1' and bit_cnt /= "000") then
            n_tx_shreg <= tx_shreg(6 downto 0) & '0';
          end if;
        end if;

      when HB_STREAM_64B =>
        if cs_sync = '1' then
          n_state <= HB_IDLE;
        else
          if sclk_rise = '1' then
            n_rx_shreg <= v_rx_byte_comb;
            n_bit_cnt  <= bit_cnt + 1;
          end if;
          if v_rx_byte_done = '1' then
            v_byte_idx := to_integer(byte_cnt(2 downto 0));
            n_pack_reg(v_byte_idx * 8 + 7 downto v_byte_idx * 8) <= v_rx_byte_comb;
            if byte_cnt = 7 then
              if opcode_r = C_CMD_WRITE_IMG then
                n_img_valid_r <= '1';
              else
                n_wgt_valid_r <= '1';
              end if;
              n_byte_cnt <= (others => '0');
            else
              n_byte_cnt <= byte_cnt + 1;
            end if;
          end if;
        end if;

      when HB_STREAM_72B =>
        if cs_sync = '1' then
          n_state <= HB_IDLE;
        else
          if sclk_rise = '1' then
            n_rx_shreg <= v_rx_byte_comb;
            n_bit_cnt  <= bit_cnt + 1;
          end if;
          if v_rx_byte_done = '1' then
            if byte_cnt <= 8 then
              v_byte_idx := to_integer(byte_cnt);
              n_pack_reg(v_byte_idx * 8 + 7 downto v_byte_idx * 8) <= v_rx_byte_comb;
            end if;
            if byte_cnt = 8 then
              n_prm_valid_r <= '1';
              n_byte_cnt    <= (others => '0');
            else
              n_byte_cnt <= byte_cnt + 1;
            end if;
          end if;
        end if;

      when HB_TX_EMB_DUMMY =>
        if cs_sync = '1' then
          n_state <= HB_IDLE;
        else
          if sclk_rise = '1' then
            n_rx_shreg <= v_rx_byte_comb;
            n_bit_cnt  <= bit_cnt + 1;
          end if;
          if v_rx_byte_done = '1' then
            -- Chot word 0 tu Emb_i va pre-fetch dia chi 1
            n_tx_word_r  <= Emb_i;
            n_tx_shreg   <= Emb_i(7 downto 0);
            n_byte_cnt   <= (others => '0');
            n_emb_addr_r <= to_unsigned(1, 4);
            n_miso_oe    <= '1';
            n_state      <= HB_TX_EMB_DATA;
          end if;
        end if;

      when HB_TX_EMB_DATA =>
        if cs_sync = '1' then
          n_state   <= HB_IDLE;
          n_miso_oe <= '0';
        else
          n_miso_oe <= '1';
          if sclk_rise = '1' then
            n_bit_cnt <= bit_cnt + 1;
          end if;
          if v_rx_byte_done = '1' then
            if byte_cnt = 7 then
              n_tx_word_r  <= Emb_i;
              n_tx_shreg   <= Emb_i(7 downto 0);
              n_byte_cnt   <= (others => '0');
              n_emb_addr_r <= emb_addr_r + 1;
            else
              v_next_b   := to_integer(byte_cnt(2 downto 0)) + 1;
              n_byte_cnt <= byte_cnt + 1;
              n_tx_shreg <= tx_word_r(v_next_b * 8 + 7 downto v_next_b * 8);
            end if;
          elsif (sclk_fall = '1' and bit_cnt /= "000") then
            n_tx_shreg <= tx_shreg(6 downto 0) & '0';
          end if;
        end if;

      when HB_WAIT_CS_HI =>
        if cs_sync = '1' then
          n_state <= HB_IDLE;
        end if;

    end case;
  end process p_comb;

  ------------------------------------------------------------------------------
  -- Process 2: Chot dong bo tat ca Flip-Flop tren canh len 100 MHz
  ------------------------------------------------------------------------------
  p_seq : process (CLK)
  begin
    if rising_edge(CLK) then
      if RST_SYS_i = '1' then
        state       <= HB_IDLE;
        sclk_ff     <= (others => '0');
        cs_ff       <= (others => '1');
        mosi_ff     <= (others => '0');
        rx_shreg    <= (others => '0');
        bit_cnt     <= (others => '0');
        tx_shreg    <= (others => '0');
        miso_oe     <= '0';
        opcode_r    <= (others => '0');
        pack_reg    <= (others => '0');
        img_valid_r <= '0';
        wgt_valid_r <= '0';
        prm_valid_r <= '0';
        tx_word_r   <= (others => '0');
        emb_addr_r  <= (others => '0');
        byte_cnt    <= (others => '0');
        pulse_cnt   <= (others => '0');
        start_r     <= '0';
        ext_rst_r   <= '0';
        ldone_r     <= '0';
      else
        -- 3-FF CDC Shift Register luon hoat dong moi chu ky
        sclk_ff     <= sclk_ff(1 downto 0) & SPI_SCLK_i;
        cs_ff       <= cs_ff(1 downto 0) & SPI_CS_n_i;
        mosi_ff     <= mosi_ff(0) & SPI_MOSI_i;

        state       <= n_state;
        rx_shreg    <= n_rx_shreg;
        bit_cnt     <= n_bit_cnt;
        tx_shreg    <= n_tx_shreg;
        miso_oe     <= n_miso_oe;
        opcode_r    <= n_opcode_r;
        pack_reg    <= n_pack_reg;
        img_valid_r <= n_img_valid_r;
        wgt_valid_r <= n_wgt_valid_r;
        prm_valid_r <= n_prm_valid_r;
        tx_word_r   <= n_tx_word_r;
        emb_addr_r  <= n_emb_addr_r;
        byte_cnt    <= n_byte_cnt;
        pulse_cnt   <= n_pulse_cnt;
        start_r     <= n_start_r;
        ext_rst_r   <= n_ext_rst_r;
        ldone_r     <= n_ldone_r;
      end if;
    end if;
  end process p_seq;

end architecture rtl;
