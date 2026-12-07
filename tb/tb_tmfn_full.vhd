--------------------------------------------------------------------------------
-- tb_tmfn_full.vhd - Testbench tu kiem tra toan mang 18 tang Bit-Exact (GHDL & Vivado)
-- Quy trinh kiem chung:
--   1) Nap anh S2D HWC-8 64-bit (2048 tu) vao Bank A khi o S_WAIT_START
--   2) Bat tay nap trong so 64-bit & tham so 72-bit cho lan luot 18 tang (L01..L18)
--   3) Khi Done_o='1', doc 16 tu 64-bit qua Emb_Addr_i (0..15) = 128 byte Embedding
--   4) Doi chieu tung bit voi packed_8pe/L18_golden_64b.mem -> yeu cau 0/128 byte lech!
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

entity tb_tmfn_full is
end entity tb_tmfn_full;

architecture sim of tb_tmfn_full is

  constant C_CLK_PERIOD : time := 10 ns; -- 100 MHz
  constant C_BASE_DIR   : string := "s2d_training_workspace/hardware_export_s2d/packed_8pe/";

  signal CLK          : std_logic := '0';
  signal Ext_RST_i    : std_logic := '1';
  signal Start_i      : std_logic := '0';
  signal Load_Done_i  : std_logic := '0';

  signal Img_Valid_i  : std_logic := '0';
  signal Img_Data_i   : std_logic_vector(63 downto 0) := (others => '0');
  signal Wgt_Valid_i  : std_logic := '0';
  signal Wgt_Data_i   : std_logic_vector(63 downto 0) := (others => '0');
  signal Prm_Valid_i  : std_logic := '0';
  signal Prm_Data_i   : std_logic_vector(71 downto 0) := (others => '0');

  signal Emb_Addr_i   : std_logic_vector(3 downto 0) := (others => '0');
  signal Emb_o        : std_logic_vector(63 downto 0);
  signal Layer_Idx_o  : std_logic_vector(4 downto 0);
  signal Load_Req_o   : std_logic;
  signal Done_o       : std_logic;

  signal sim_done     : boolean := false;

  function hex_char_to_nibble(c : character) return std_logic_vector is
  begin
    case c is
      when '0' => return "0000";
      when '1' => return "0001";
      when '2' => return "0010";
      when '3' => return "0011";
      when '4' => return "0100";
      when '5' => return "0101";
      when '6' => return "0110";
      when '7' => return "0111";
      when '8' => return "1000";
      when '9' => return "1001";
      when 'a' | 'A' => return "1010";
      when 'b' | 'B' => return "1011";
      when 'c' | 'C' => return "1100";
      when 'd' | 'D' => return "1101";
      when 'e' | 'E' => return "1110";
      when 'f' | 'F' => return "1111";
      when others => return "0000";
    end case;
  end function;

  function hex_str_to_slv(s : string; width : natural) return std_logic_vector is
    variable res : std_logic_vector(width - 1 downto 0) := (others => '0');
    variable nib : natural := width / 4;
  begin
    for i in 0 to nib - 1 loop
      res(width - 1 - 4 * i downto width - 4 - 4 * i) := hex_char_to_nibble(s(s'left + i));
    end loop;
    return res;
  end function;

  function two_digit(n : integer) return string is
    variable d1 : integer := n / 10;
    variable d0 : integer := n mod 10;
    variable s  : string(1 to 2);
  begin
    s(1) := character'val(character'pos('0') + d1);
    s(2) := character'val(character'pos('0') + d0);
    return s;
  end function;

begin

  -- Xung nhip 100 MHz
  p_clk : process
  begin
    while not sim_done loop
      CLK <= '0'; wait for C_CLK_PERIOD / 2;
      CLK <= '1'; wait for C_CLK_PERIOD / 2;
    end loop;
    wait;
  end process;

  -- Ket noi loi tang toc TinyMobileFaceNet-S2D Accelerator (V2)
  u_dut : entity work.tmfn_top
    port map (
      CLK         => CLK,
      Ext_RST_i   => Ext_RST_i,
      Start_i     => Start_i,
      Load_Done_i => Load_Done_i,
      Img_Valid_i => Img_Valid_i,
      Img_Data_i  => Img_Data_i,
      Wgt_Valid_i => Wgt_Valid_i,
      Wgt_Data_i  => Wgt_Data_i,
      Prm_Valid_i => Prm_Valid_i,
      Prm_Data_i  => Prm_Data_i,
      Emb_Addr_i  => Emb_Addr_i,
      Emb_o       => Emb_o,
      Layer_Idx_o => Layer_Idx_o,
      Load_Req_o  => Load_Req_o,
      Done_o      => Done_o
    );

  -- Mo hinh Host (Raspberry Pi 5) nap du lieu & tu kiem chung Bit-Exact
  p_stim : process
    file f_img      : text;
    file f_wgt      : text;
    file f_prm      : text;
    file f_gold     : text;
    variable v_line : line;
    variable s64    : string(1 to 16);
    variable s72    : string(1 to 18);
    variable v_gold : std_logic_vector(63 downto 0);
    variable v_lay  : integer;
    variable v_err  : integer := 0;
    variable v_cyc_total   : integer := 0;
    variable v_cyc_compute : integer := 0;
    variable v_wgt_cnt     : integer;
    variable v_prm_cnt     : integer;
    variable v_got_b       : integer;
    variable v_exp_b       : integer;
  begin
    report "=== [TB] BAT DAU MO PHONG BIT-EXACT TOAN MANG 18 TANG (8-PE @ 100 MHz) ===";

    -- 1. Giu reset dong bo vai chu ky roi nha ve S_WAIT_START (Img_sel='1')
    Ext_RST_i <= '1';
    for i in 1 to 5 loop
      wait until rising_edge(CLK);
    end loop;
    Ext_RST_i <= '0';
    for i in 1 to 5 loop
      wait until rising_edge(CLK);
    end loop;

    -- 2. Nap anh S2D 32x32x16 HWC-8 (2048 tu 64-bit) vao Bank A
    file_open(f_img, C_BASE_DIR & "input_hwc8_64b.mem", read_mode);
    while not endfile(f_img) loop
      readline(f_img, v_line);
      if v_line'length >= 16 then
        read(v_line, s64);
        Img_Valid_i <= '1';
        Img_Data_i  <= hex_str_to_slv(s64, 64);
        wait until rising_edge(CLK);
      end if;
    end loop;
    file_close(f_img);
    Img_Valid_i <= '0';
    wait until rising_edge(CLK);

    -- 3. Bat Start_i khoi chay toan mang 18 tang
    Start_i <= '1';

    -- 4. Vong lap phuc vu Host Stream Load cho 18 tang (L01..L18)
    for l_idx in 0 to 17 loop
      -- Cho Load_Req_o = '1' (tai S_LOAD_CFG -> S_WAIT_LOAD)
      while Load_Req_o /= '1' loop
        wait until rising_edge(CLK);
        v_cyc_compute := v_cyc_compute + 1;
      end loop;
      -- Doi them 1 canh de Cfg_ld xong (da xoa con tro ghi w_wr_clr/p_wr_clr)
      wait until rising_edge(CLK);
      v_lay := to_integer(unsigned(Layer_Idx_o));
      assert v_lay = l_idx
        report "Sai thu tu tang Layer_Idx_o!" severity failure;

      -- Nap trong so 64-bit cho tang hien tai
      v_wgt_cnt := 0;
      file_open(f_wgt, C_BASE_DIR & "L" & two_digit(l_idx + 1) & "_wgt_64b.mem", read_mode);
      while not endfile(f_wgt) loop
        readline(f_wgt, v_line);
        if v_line'length >= 16 then
          read(v_line, s64);
          Wgt_Valid_i <= '1';
          Wgt_Data_i  <= hex_str_to_slv(s64, 64);
          wait until rising_edge(CLK);
          v_wgt_cnt := v_wgt_cnt + 1;
        end if;
      end loop;
      file_close(f_wgt);
      Wgt_Valid_i <= '0';

      -- Nap tham so dong goi 72-bit cho tang hien tai
      v_prm_cnt := 0;
      file_open(f_prm, C_BASE_DIR & "L" & two_digit(l_idx + 1) & "_prm_72b.mem", read_mode);
      while not endfile(f_prm) loop
        readline(f_prm, v_line);
        if v_line'length >= 18 then
          read(v_line, s72);
          Prm_Valid_i <= '1';
          Prm_Data_i  <= hex_str_to_slv(s72, 72);
          wait until rising_edge(CLK);
          v_prm_cnt := v_prm_cnt + 1;
        end if;
      end loop;
      file_close(f_prm);
      Prm_Valid_i <= '0';

      -- Tao canh len Load_Done_i (qua 2-FF Sync + Load_Done_rise trong Controller)
      wait until rising_edge(CLK);
      Load_Done_i <= '1';
      while Load_Req_o = '1' loop
        wait until rising_edge(CLK);
      end loop;
      Load_Done_i <= '0';

      report "  [HOST] Da nap xong tang L" & two_digit(l_idx + 1) &
             " (wgt=" & integer'image(v_wgt_cnt) & " words, prm=" & integer'image(v_prm_cnt) & " words)";
    end loop;

    -- 5. Cho Done_o = '1' ket thuc tang L18
    while Done_o /= '1' loop
      wait until rising_edge(CLK);
      v_cyc_compute := v_cyc_compute + 1;
    end loop;

    report "=== [TB] HOAN TAT 18 TANG! So chu ky tinh toan loi (uoc luong) = " & integer'image(v_cyc_compute) & " ===";

    -- 6. Doc 16 tu 64-bit (128 byte) tu Emb_o va doi chieu tung byte voi L18_golden_64b.mem
    file_open(f_gold, C_BASE_DIR & "L18_golden_64b.mem", read_mode);
    v_err := 0;
    for a in 0 to 15 loop
      Emb_Addr_i <= std_logic_vector(to_unsigned(a, 4));
      wait for 2 ns;
      readline(f_gold, v_line);
      read(v_line, s64);
      v_gold := hex_str_to_slv(s64, 64);

      if Emb_o /= v_gold then
        for b in 0 to 7 loop
          v_got_b := to_integer(signed(Emb_o(8 * b + 7 downto 8 * b)));
          v_exp_b := to_integer(signed(v_gold(8 * b + 7 downto 8 * b)));
          if v_got_b /= v_exp_b then
            v_err := v_err + 1;
            report "  [MISMATCH] Emb[" & integer'image(a * 8 + b) & "]: got=" &
                   integer'image(v_got_b) & " expected=" & integer'image(v_exp_b)
                   severity error;
          end if;
        end loop;
      end if;
    end loop;
    file_close(f_gold);

    -- Nha Start_i ve 0 kiem tra vong hoi S_WAIT_DROP -> S_RESET
    Start_i <= '0';
    for i in 1 to 6 loop
      wait until rising_edge(CLK);
    end loop;

    assert v_err = 0
      report "[FAIL] Co " & integer'image(v_err) & "/128 byte sai lech so voi Golden Vector!"
      severity failure;

    report "=== [PASS] 128/128 BYTES EMBEDDING KHOP TUYET DOI 100.00% BIT-EXACT! ===";
    sim_done <= true;
    wait;
  end process;

end architecture sim;
