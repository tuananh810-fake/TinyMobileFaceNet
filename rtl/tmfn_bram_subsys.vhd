--------------------------------------------------------------------------------
-- tmfn_bram_subsys.vhd - Khoi 1-4: He thong 4 bo nho noi BRAM (18.0 RAMB36E1)
--   1) Ping-Pong BRAM (Bank A + B): 2 x (2048 x 64-bit) = 8.0 RAMB36E1
--   2) Weight Buffer (Per-Layer)  : 4096 x 64-bit       = 8.0 RAMB36E1
--   3) Param Buffer  (Packed 72b) :  512 x 72-bit       = 1.0 RAMB36E1
--   4) Skip BRAM     (Residual)   :  512 x 64-bit       = 1.0 RAMB36E1
-- Quy tac Xilinx UG473: Doc dong bo 1-clk, TUYET DOI KHONG reset mang RAM.
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tmfn_bram_subsys is
  port (
    CLK          : in  std_logic;
    Bank_sel     : in  std_logic;  -- '0': Doc Bank A / Ghi Bank B; '1': Doc Bank B / Ghi Bank A
    Img_sel      : in  std_logic;  -- '1' o S_WAIT_START cho phep Host nap anh vao Bank A
    Img_Valid_i  : in  std_logic;
    Img_Data_i   : in  std_logic_vector(63 downto 0);
    img_wr_clr   : in  std_logic;  -- Noi voi Reg_clr o Top-Level

    Wgt_Valid_i  : in  std_logic;
    Wgt_Data_i   : in  std_logic_vector(63 downto 0);
    w_wr_clr     : in  std_logic;  -- Noi voi Cfg_ld o Top-Level

    Prm_Valid_i  : in  std_logic;
    Prm_Data_i   : in  std_logic_vector(71 downto 0);
    p_wr_clr     : in  std_logic;  -- Noi voi Cfg_ld o Top-Level

    Out_we       : in  std_logic;
    Skip_we      : in  std_logic;
    Pack_64b     : in  std_logic_vector(63 downto 0);

    act_addr     : in  std_logic_vector(10 downto 0);
    out_addr     : in  std_logic_vector(10 downto 0);
    w_addr       : in  std_logic_vector(11 downto 0);
    prm_addr     : in  std_logic_vector(7 downto 0);

    Act_64b      : out std_logic_vector(63 downto 0);
    Wgt_64b      : out std_logic_vector(63 downto 0);
    Bias_32b     : out std_logic_vector(31 downto 0);
    M_32b        : out std_logic_vector(31 downto 0);
    Alpha_8b     : out std_logic_vector(7 downto 0);
    Skip_64b     : out std_logic_vector(63 downto 0)
  );
end entity tmfn_bram_subsys;

architecture rtl of tmfn_bram_subsys is

  type t_ram_2048x64 is array (0 to 2047) of std_logic_vector(63 downto 0);
  type t_ram_4096x64 is array (0 to 4095) of std_logic_vector(63 downto 0);
  type t_ram_512x72  is array (0 to 511)  of std_logic_vector(71 downto 0);
  type t_ram_512x64  is array (0 to 511)  of std_logic_vector(63 downto 0);

  signal bank_a   : t_ram_2048x64;
  signal bank_b   : t_ram_2048x64;
  signal wgt_ram  : t_ram_4096x64;
  signal prm_ram  : t_ram_512x72;
  signal skip_ram : t_ram_512x64;

  attribute ram_style : string;
  attribute ram_style of bank_a   : signal is "block";
  attribute ram_style of bank_b   : signal is "block";
  attribute ram_style of wgt_ram  : signal is "block";
  attribute ram_style of prm_ram  : signal is "block";
  attribute ram_style of skip_ram : signal is "block";

  signal img_wr_ptr : unsigned(10 downto 0) := (others => '0');
  signal wgt_wr_ptr : unsigned(11 downto 0) := (others => '0');
  signal prm_wr_ptr : unsigned(8 downto 0)  := (others => '0');

  signal bank_a_q   : std_logic_vector(63 downto 0) := (others => '0');
  signal bank_b_q   : std_logic_vector(63 downto 0) := (others => '0');
  signal prm_q      : std_logic_vector(71 downto 0) := (others => '0');
  signal bank_sel_d : std_logic := '0';

begin

  -- Con tro ghi tu tang cho luong nap tu Host
  p_ptrs : process(CLK)
  begin
    if rising_edge(CLK) then
      if img_wr_clr = '1' then
        img_wr_ptr <= (others => '0');
      elsif Img_sel = '1' and Img_Valid_i = '1' then
        img_wr_ptr <= img_wr_ptr + 1;
      end if;

      if w_wr_clr = '1' then
        wgt_wr_ptr <= (others => '0');
      elsif Wgt_Valid_i = '1' then
        wgt_wr_ptr <= wgt_wr_ptr + 1;
      end if;

      if p_wr_clr = '1' then
        prm_wr_ptr <= (others => '0');
      elsif Prm_Valid_i = '1' then
        prm_wr_ptr <= prm_wr_ptr + 1;
      end if;

      bank_sel_d <= Bank_sel;
    end if;
  end process;

  -- Khoi 1A: Bank A (SDP 2048x64, No-Reset)
  p_bank_a : process(CLK)
  begin
    if rising_edge(CLK) then
      if Img_sel = '1' and Img_Valid_i = '1' then
        bank_a(to_integer(img_wr_ptr)) <= Img_Data_i;
      elsif Out_we = '1' and Bank_sel = '1' then
        bank_a(to_integer(unsigned(out_addr))) <= Pack_64b;
      end if;
      bank_a_q <= bank_a(to_integer(unsigned(act_addr)));
    end if;
  end process;

  -- Khoi 1B: Bank B (SDP 2048x64, No-Reset)
  p_bank_b : process(CLK)
  begin
    if rising_edge(CLK) then
      if Out_we = '1' and Bank_sel = '0' then
        bank_b(to_integer(unsigned(out_addr))) <= Pack_64b;
      end if;
      bank_b_q <= bank_b(to_integer(unsigned(act_addr)));
    end if;
  end process;

  Act_64b <= bank_a_q when bank_sel_d = '0' else bank_b_q;

  -- Khoi 2: Weight Buffer (SDP 4096x64, No-Reset)
  p_wgt : process(CLK)
  begin
    if rising_edge(CLK) then
      if Wgt_Valid_i = '1' then
        wgt_ram(to_integer(wgt_wr_ptr)) <= Wgt_Data_i;
      end if;
      Wgt_64b <= wgt_ram(to_integer(unsigned(w_addr)));
    end if;
  end process;

  -- Khoi 3: Param Buffer (SDP 512x72, No-Reset)
  p_prm : process(CLK)
  begin
    if rising_edge(CLK) then
      if Prm_Valid_i = '1' then
        prm_ram(to_integer(prm_wr_ptr)) <= Prm_Data_i;
      end if;
      prm_q <= prm_ram(to_integer(unsigned('0' & prm_addr)));
    end if;
  end process;

  Bias_32b <= prm_q(71 downto 40);
  M_32b    <= prm_q(39 downto 8);
  Alpha_8b <= prm_q(7 downto 0);

  -- Khoi 4: Skip BRAM (SDP 512x64, No-Reset)
  p_skip : process(CLK)
  begin
    if rising_edge(CLK) then
      if Skip_we = '1' then
        skip_ram(to_integer(unsigned(out_addr(8 downto 0)))) <= Pack_64b;
      end if;
      Skip_64b <= skip_ram(to_integer(unsigned(out_addr(8 downto 0))));
    end if;
  end process;

end architecture rtl;
