--------------------------------------------------------------------------------
-- tmfn_out_pack.vhd - Khoi 9: Out_Pack_Reg (64-bit) & Emb_Out_Buf (128 B LUTRAM)
-- Chuc nang:
--   - Gom 8 byte INT8 lan luot tu tang P4 (v_p3='1', lane_d3=0..7) thanh tu 64-bit
--   - Luu tron 16 tu 64-bit (128 B) vector dac trung tang L18 trong Distributed LUTRAM
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity tmfn_out_pack is
  port (
    CLK        : in  std_logic;
    v_p3       : in  std_logic;
    Emb_we     : in  std_logic;
    q_out      : in  std_logic_vector(7 downto 0);
    lane_d3    : in  std_logic_vector(2 downto 0);
    ocg_in     : in  std_logic_vector(3 downto 0);
    Emb_Addr_i : in  std_logic_vector(3 downto 0);
    Pack_64b   : out std_logic_vector(63 downto 0);
    Emb_o      : out std_logic_vector(63 downto 0)
  );
end entity tmfn_out_pack;

architecture rtl of tmfn_out_pack is

  type t_emb_ram is array (0 to 15) of std_logic_vector(63 downto 0);

  signal pack_reg : std_logic_vector(63 downto 0) := (others => '0');
  signal emb_ram  : t_emb_ram := (others => (others => '0'));

  attribute ram_style : string;
  attribute ram_style of emb_ram : signal is "distributed";

begin

  p_pack_emb : process(CLK)
    variable idx : integer range 0 to 7;
  begin
    if rising_edge(CLK) then
      if v_p3 = '1' then
        idx := to_integer(unsigned(lane_d3));
        pack_reg(8 * idx + 7 downto 8 * idx) <= q_out;
      end if;

      if Emb_we = '1' then
        emb_ram(to_integer(unsigned(ocg_in))) <= pack_reg;
      end if;
    end if;
  end process;

  Pack_64b <= pack_reg;
  Emb_o    <= emb_ram(to_integer(unsigned(Emb_Addr_i)));

end architecture rtl;
