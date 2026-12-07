--------------------------------------------------------------------------------
-- tmfn_post_proc_2dsp.vhd - Khoi 7: Post_Proc_2DSP (Pipeline 4 tang Bit-Exact)
-- Tai nguyen: 2 DSP48E1 (DSP #9 Requant + DSP #10 PReLU/Res) + ~40 LUT (x_skip*m_skip)
-- Duong ong 4 tang:
--   P1 (R_P1)   : Dong bo acc_in voi Param Buffer & Skip BRAM (1 clk)
--   P2 (MREG_9) : acc_b = acc + Bias (25b) -> DSP #9 (25x18) || LUT (x_skip * m_skip)
--   P3 (R_P3)   : SymRoundShift(16) -> DSP #10 (PReLU Q0.7 >>> 7 | Res Add | Bypass)
--   P4 (Comb)   : SymRoundShift(15 neu has_res) -> Clamp[-127, +127] -> q_out
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tmfn_pkg.all;

entity tmfn_post_proc_2dsp is
  port (
    CLK        : in  std_logic;
    RST_sync   : in  std_logic;
    Pipe_clr   : in  std_logic;
    Post_en    : in  std_logic;
    Pipe_en    : in  std_logic;
    has_prelu  : in  std_logic;
    has_res    : in  std_logic;
    res_sel    : in  std_logic;  -- '0': Stage 2 (L09), '1': Stage 4 (L15)
    acc_in     : in  std_logic_vector(31 downto 0);
    lane_in    : in  std_logic_vector(2 downto 0);
    Bias_32b   : in  std_logic_vector(31 downto 0);
    M_32b      : in  std_logic_vector(31 downto 0);
    Alpha_8b   : in  std_logic_vector(7 downto 0);
    Skip_64b   : in  std_logic_vector(63 downto 0);
    q_out      : out std_logic_vector(7 downto 0);
    lane_d3    : out std_logic_vector(2 downto 0);
    v_p3       : out std_logic
  );
end entity tmfn_post_proc_2dsp;

architecture rtl of tmfn_post_proc_2dsp is

  -- Thanh ghi tang P1
  signal acc_r1     : signed(31 downto 0) := (others => '0');
  signal lane_r1    : std_logic_vector(2 downto 0) := (others => '0');
  signal v_r1       : std_logic := '0';

  -- Thanh ghi tang P2 (MREG_9 + R_P2)
  signal prod_9_r2  : signed(42 downto 0) := (others => '0'); -- 25b x 18b = 43b
  signal skip_t_r2  : signed(24 downto 0) := (others => '0'); -- 8b x 16b = 24b (du 1b dau)
  signal alpha_r2   : signed(7 downto 0)  := (others => '0');
  signal lane_r2    : std_logic_vector(2 downto 0) := (others => '0');
  signal v_r2       : std_logic := '0';

  -- Thanh ghi tang P3 (R_P3)
  signal y_p3_r3    : signed(31 downto 0) := (others => '0');
  signal lane_r3    : std_logic_vector(2 downto 0) := (others => '0');
  signal v_r3       : std_logic := '0';

  attribute use_dsp : string;
  attribute use_dsp of prod_9_r2 : signal is "yes";
  attribute use_dsp of y_p3_r3   : signal is "yes";

begin

  p_pipe : process(CLK)
    variable v_acc_b      : signed(24 downto 0);
    variable v_m18        : signed(17 downto 0);
    variable v_x_skip     : signed(7 downto 0);
    variable v_m_skip     : signed(16 downto 0);
    variable v_lane1_idx  : integer range 0 to 7;
    variable v_p36        : signed(35 downto 0);
    variable v_y_req      : signed(35 downto 0);
    variable v_prelu_prod : signed(33 downto 0);
    variable v_x_br       : signed(7 downto 0);
    variable v_m_br       : signed(16 downto 0);
    variable v_res_sum    : signed(31 downto 0);
  begin
    if rising_edge(CLK) then
      if RST_sync = '1' or Pipe_clr = '1' then
        v_r1 <= '0';
        v_r2 <= '0';
        v_r3 <= '0';
      elsif Pipe_en = '1' then
        -- Tang P1: Chot acc_in khop canh ra cua Param Buffer & Skip BRAM
        acc_r1  <= signed(acc_in);
        lane_r1 <= lane_in;
        v_r1    <= Post_en;

        -- Tang P2: DSP #9 (25x18) || LUT const mult (x_skip * m_skip)
        v_acc_b     := resize(acc_r1, 25) + resize(signed(Bias_32b), 25);
        v_m18       := signed(M_32b(17 downto 0));
        prod_9_r2   <= v_acc_b * v_m18;

        v_lane1_idx := to_integer(unsigned(lane_r1));
        v_x_skip    := signed(Skip_64b(8 * v_lane1_idx + 7 downto 8 * v_lane1_idx));
        if res_sel = '0' then
          v_m_skip := to_signed(C_RES2_M_SKIP, 17);
        else
          v_m_skip := to_signed(C_RES4_M_SKIP, 17);
        end if;
        skip_t_r2 <= resize(v_x_skip * v_m_skip, 25);
        alpha_r2  <= signed(Alpha_8b);
        lane_r2   <= lane_r1;
        v_r2      <= v_r1;

        -- Tang P3: SymRoundShift(16) + DSP #10 (PReLU / Residual / Bypass)
        v_p36   := prod_9_r2(35 downto 0);
        v_y_req := sym_round_shift(v_p36, 16);

        if has_prelu = '1' and v_y_req < 0 then
          v_prelu_prod := resize(v_y_req, 25) * resize(alpha_r2, 9);
          y_p3_r3      <= resize(shift_right(v_prelu_prod, 7), 32);
        elsif has_res = '1' then
          v_x_br := clamp127(v_y_req);
          if res_sel = '0' then
            v_m_br := to_signed(C_RES2_M_BRANCH, 17);
          else
            v_m_br := to_signed(C_RES4_M_BRANCH, 17);
          end if;
          v_res_sum := resize(v_x_br * v_m_br, 32) + resize(skip_t_r2, 32);
          y_p3_r3   <= v_res_sum;
        else
          y_p3_r3 <= resize(v_y_req, 32);
        end if;

        lane_r3 <= lane_r2;
        v_r3    <= v_r2;
      end if;
    end if;
  end process;

  -- Tang P4 (To hop gon < 4.0 ns): SymRoundShift(15) cho Residual + Clamp[-127, +127]
  p_p4 : process(y_p3_r3, has_res)
    variable v_tmp : signed(31 downto 0);
  begin
    if has_res = '1' then
      v_tmp := sym_round_shift(y_p3_r3, 15);
      q_out <= std_logic_vector(clamp127(v_tmp));
    else
      q_out <= std_logic_vector(clamp127(y_p3_r3));
    end if;
  end process;

  lane_d3 <= lane_r3;
  v_p3    <= v_r3;

end architecture rtl;
