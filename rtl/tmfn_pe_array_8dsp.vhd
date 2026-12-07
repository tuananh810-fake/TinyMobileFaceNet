--------------------------------------------------------------------------------
-- tmfn_pe_array_8dsp.vhd - Khoi 6: PE_Array_8DSP (Mang MAC 3 tang - 8 DSP48E1)
-- Kien truc suy luan chuan AMD Vivado (UG479):
--   - Tang M2: Thanh ghi tich MREG[0..7] (16-bit co dau, KHONG reset)
--   - Tang M3: Thanh ghi tich luy PREG[0..7] (48-bit co dau, reset dong bo PE_clr)
--   - Hieu suat su dung PE: 100% tren moi tang (Std, DW, PW, GDW), 0 bo cong LUT ngoai.
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tmfn_pe_array_8dsp is
  port (
    CLK        : in  std_logic;
    PE_clr     : in  std_logic;
    PE_en      : in  std_logic;
    v_m2       : in  std_logic;
    a_vec_64b  : in  std_logic_vector(63 downto 0);
    Wgt_64b    : in  std_logic_vector(63 downto 0);
    lane_sel   : in  std_logic_vector(2 downto 0);
    acc_lane_o : out std_logic_vector(31 downto 0)
  );
end entity tmfn_pe_array_8dsp;

architecture rtl of tmfn_pe_array_8dsp is

  type t_mreg_arr is array (0 to 7) of signed(15 downto 0);
  type t_preg_arr is array (0 to 7) of signed(47 downto 0);

  signal mreg : t_mreg_arr := (others => (others => '0'));
  signal preg : t_preg_arr := (others => (others => '0'));

  attribute use_dsp : string;
  attribute use_dsp of mreg : signal is "yes";
  attribute use_dsp of preg : signal is "yes";

begin

  gen_pe : for k in 0 to 7 generate
    signal a_k : signed(7 downto 0);
    signal w_k : signed(7 downto 0);
  begin
    a_k <= signed(a_vec_64b(8 * k + 7 downto 8 * k));
    w_k <= signed(Wgt_64b(8 * k + 7 downto 8 * k));

    p_dsp : process(CLK)
    begin
      if rising_edge(CLK) then
        -- Tang M2: thanh ghi MREG noi bo DSP48E1 (khong reset de toi uu dong goi DSP)
        mreg(k) <= a_k * w_k;

        -- Tang M3: thanh ghi PREG 48-bit noi bo DSP48E1 (reset dong bo RSTP)
        if PE_clr = '1' then
          preg(k) <= (others => '0');
        elsif PE_en = '1' and v_m2 = '1' then
          preg(k) <= preg(k) + resize(mreg(k), 48);
        end if;
      end if;
    end process;
  end generate;

  -- Bo don kenh 8x1 chon lan dua sang tang P1 cua Post_Proc_2DSP
  acc_lane_o <= std_logic_vector(preg(to_integer(unsigned(lane_sel)))(31 downto 0));

end architecture rtl;
