--------------------------------------------------------------------------------
-- tmfn_data_router.vhd - Khoi 5: Data Router Mux & Pipe_Delay_Reg (Tang M2)
-- Chuc nang:
--   - Tre dong bo 1 nhip (khop BRAM) cho is_pad_0, sub_ic_0, v_m1 <= AGU_en
--   - Tre dong bo 2 nhip (khop MREG) cho v_m2 <= v_m1
--   - Dinh tuyen Zero-Pad / Quang ba 1B->8 (pe_mode='0') / Song song 8B (pe_mode='1')
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tmfn_data_router is
  port (
    CLK        : in  std_logic;
    RST_sync   : in  std_logic;
    Pipe_clr   : in  std_logic;
    Act_64b    : in  std_logic_vector(63 downto 0);
    AGU_en     : in  std_logic;
    is_pad_0   : in  std_logic;
    sub_ic_0   : in  std_logic_vector(2 downto 0);
    pe_mode    : in  std_logic;  -- '0': Std/PW (1B->8), '1': DW/GDW (8B)
    a_vec_64b  : out std_logic_vector(63 downto 0);
    v_m2       : out std_logic
  );
end entity tmfn_data_router;

architecture rtl of tmfn_data_router is
  signal is_pad_d1 : std_logic := '0';
  signal sub_ic_d1 : std_logic_vector(2 downto 0) := (others => '0');
  signal v_m1      : std_logic := '0';
  signal v_m2_r    : std_logic := '0';
begin

  -- Thanh ghi tre dong bo 1-2 chu ky ong MAC
  p_delay : process(CLK)
  begin
    if rising_edge(CLK) then
      if RST_sync = '1' or Pipe_clr = '1' then
        is_pad_d1 <= '0';
        sub_ic_d1 <= (others => '0');
        v_m1      <= '0';
        v_m2_r    <= '0';
      else
        is_pad_d1 <= is_pad_0;
        sub_ic_d1 <= sub_ic_0;
        v_m1      <= AGU_en;
        v_m2_r    <= v_m1;
      end if;
    end if;
  end process;

  v_m2 <= v_m2_r;

  -- Khoi Data Router to hop (~1.2 ns)
  p_mux : process(Act_64b, is_pad_d1, sub_ic_d1, pe_mode)
    variable sel_byte : std_logic_vector(7 downto 0);
    variable idx      : integer range 0 to 7;
  begin
    if is_pad_d1 = '1' then
      a_vec_64b <= (others => '0');
    elsif pe_mode = '0' then
      idx      := to_integer(unsigned(sub_ic_d1));
      sel_byte := Act_64b(8 * idx + 7 downto 8 * idx);
      for k in 0 to 7 loop
        a_vec_64b(8 * k + 7 downto 8 * k) <= sel_byte;
      end loop;
    else
      a_vec_64b <= Act_64b;
    end if;
  end process;

end architecture rtl;
