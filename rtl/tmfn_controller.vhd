--------------------------------------------------------------------------------
-- tmfn_controller.vhd - Khoi 10: Bo dieu khien FSM 16 trang thai (4-bit) & 2-FF CDC
-- Tan so muc tieu: 100 MHz (dong bo 1 mien xung nhip, 0 Latch)
-- Giao tiep CDC Host -> FPGA:
--   - 2-FF Synchronizer (ASYNC_REG = "TRUE") cho Start_i, Load_Done_i, Ext_RST_i
--   - Mach phat hien canh len Load_Done_rise chong troi tang S_WAIT_LOAD
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;

entity tmfn_controller is
  port (
    CLK, Ext_RST_i, Start_i, Load_Done_i          : in  std_logic;
    Mac_done, Flush2_done, Post_done, Flush3_done : in  std_logic;
    Layer_done, All_done, Save_skip_i, Is_L18_i   : in  std_logic;
    Load_Req_o, Done_o, RST_sync_o, Img_sel       : out std_logic;
    Reg_clr, Pipe_clr, Layer_clr, Layer_inc       : out std_logic;
    Bank_clr, Bank_tgl, Cfg_ld, Coord_clr         : out std_logic;
    Coord_inc, Step_clr, Step_inc                 : out std_logic;
    Lane_clr, Lane_inc, Flush_clr, Flush_inc      : out std_logic;
    PE_clr, PE_en, AGU_en, Post_en, Pipe_en       : out std_logic;
    Out_we, Skip_we, Emb_we                       : out std_logic
  );
end entity tmfn_controller;

architecture rtl of tmfn_controller is

  signal curr_q, next_i     : std_logic_vector(3 downto 0) := "0000";
  signal start_ff, ldone_ff : std_logic_vector(1 downto 0) := "00";
  signal rst_ff             : std_logic_vector(1 downto 0) := "11";
  signal ldone_d            : std_logic := '0';
  signal ldone_rise         : std_logic := '0';

  attribute ASYNC_REG : string;
  attribute ASYNC_REG of start_ff : signal is "TRUE";
  attribute ASYNC_REG of ldone_ff : signal is "TRUE";
  attribute ASYNC_REG of rst_ff   : signal is "TRUE";

begin

  RST_sync_o <= rst_ff(1);
  ldone_rise <= ldone_ff(1) and (not ldone_d);

  -- 1) 2-FF Synchronizers (Host CDC -> 100 MHz) + Rising-Edge + State Reg 4-bit
  p_seq : process(CLK)
  begin
    if rising_edge(CLK) then
      start_ff <= start_ff(0) & Start_i;
      ldone_ff <= ldone_ff(0) & Load_Done_i;
      ldone_d  <= ldone_ff(1);
      rst_ff   <= rst_ff(0) & Ext_RST_i;

      if rst_ff(1) = '1' then
        curr_q <= "0000";
      else
        curr_q <= next_i;
      end if;
    end if;
  end process;

  -- 2) Combinational Logic (Default '0' -> Latch-Free, 1-Cycle/MAC + Pipeline Flush)
  p_comb : process(curr_q, start_ff, ldone_rise, Mac_done, Flush2_done,
                   Post_done, Flush3_done, Layer_done, All_done,
                   Save_skip_i, Is_L18_i)
  begin
    next_i     <= curr_q;
    Load_Req_o <= '0'; Done_o    <= '0'; Img_sel   <= '0'; Reg_clr   <= '0'; Pipe_clr  <= '0';
    Layer_clr  <= '0'; Layer_inc <= '0'; Bank_clr  <= '0'; Bank_tgl  <= '0';
    Cfg_ld     <= '0'; Coord_clr <= '0'; Coord_inc <= '0';
    Step_clr   <= '0'; Step_inc  <= '0'; Lane_clr  <= '0'; Lane_inc  <= '0';
    Flush_clr  <= '0'; Flush_inc <= '0';
    PE_clr     <= '0'; PE_en     <= '0'; AGU_en    <= '0'; Post_en   <= '0'; Pipe_en   <= '0';
    Out_we     <= '0'; Skip_we   <= '0'; Emb_we    <= '0';

    case curr_q is
      when "0000" => -- 1: S_RESET
        Reg_clr  <= '1';
        Pipe_clr <= '1';
        next_i   <= "0001";

      when "0001" => -- 2: S_WAIT_START (Img_sel='1' cho Host nap anh S2D vao Bank A)
        Img_sel <= '1';
        if start_ff(1) = '1' then
          next_i <= "0010";
        end if;

      when "0010" => -- 3: S_INIT_NET
        Layer_clr <= '1';
        Bank_clr  <= '1';
        next_i    <= "0011";

      when "0011" => -- 4: S_LOAD_CFG
        Cfg_ld     <= '1';
        Coord_clr  <= '1';
        Load_Req_o <= '1';
        next_i     <= "0100";

      when "0100" => -- 5: S_WAIT_LOAD
        Load_Req_o <= '1';
        if ldone_rise = '1' then
          next_i <= "0101";
        end if;

      when "0101" => -- 6: S_CLR_ACC
        PE_clr    <= '1';
        Step_clr  <= '1';
        Lane_clr  <= '1';
        Flush_clr <= '1';
        next_i    <= "0110";

      when "0110" => -- 7: S_MAC_RUN (1 clk/MAC)
        AGU_en    <= '1';
        PE_en     <= '1';
        Step_inc  <= '1';
        Flush_clr <= '1';
        if Mac_done = '1' then
          next_i <= "0111";
        end if;

      when "0111" => -- 8: S_MAC_FLUSH (2 clk)
        PE_en     <= '1';
        Flush_inc <= '1';
        if Flush2_done = '1' then
          Flush_clr <= '1';
          next_i    <= "1000";
        end if;

      when "1000" => -- 9: S_POST_RUN (8 lanes)
        Post_en   <= '1';
        Pipe_en   <= '1';
        Lane_inc  <= '1';
        Flush_clr <= '1';
        if Post_done = '1' then
          next_i <= "1001";
        end if;

      when "1001" => -- 10: S_POST_FLUSH (3 clk)
        Pipe_en   <= '1';
        Flush_inc <= '1';
        if Flush3_done = '1' then
          next_i <= "1010";
        end if;

      when "1010" => -- 11: S_WRITE_OUT
        Out_we    <= '1';
        Coord_inc <= '1';
        Skip_we   <= Save_skip_i;
        Emb_we    <= Is_L18_i;
        next_i    <= "1011";

      when "1011" => -- 12: S_CHK_LAYER
        if Layer_done = '1' then
          next_i <= "1100";
        else
          next_i <= "0101";
        end if;

      when "1100" => -- 13: S_SWAP_BANK
        Bank_tgl <= '1';
        next_i   <= "1101";

      when "1101" => -- 14: S_CHK_ALL
        if All_done = '1' then
          next_i <= "1110";
        else
          Layer_inc <= '1';
          next_i    <= "0011";
        end if;

      when "1110" => -- 15: S_DONE
        Done_o <= '1';
        next_i <= "1111";

      when "1111" => -- 16: S_WAIT_DROP
        Done_o <= '1';
        if start_ff(1) = '0' then
          next_i <= "0000";
        end if;

      when others =>
        next_i <= "0000";
    end case;
  end process;

end architecture rtl;
