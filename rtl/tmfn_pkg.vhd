--------------------------------------------------------------------------------
-- tmfn_pkg.vhd - Package hang so, Layer Config ROM (18 tang) & Ham toan hoc Bit-Exact
-- Kien truc: TinyMobileFaceNet-S2D Accelerator V2 (8 PE + 2 Post-Proc = 10 DSP48E1)
-- Phan cung muc tieu: AMD Spartan-7 XC7S25CSGA225-1 @ 100 MHz
-- Tuong thich: VHDL-93 / VHDL-2008 (AMD Vivado & GHDL)
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

package tmfn_pkg is

  -- He so cong Residual Stage 2 (L09) va Stage 4 (L15) tu hardware_export_s2d/quant_params.json
  constant C_RES2_M_SKIP   : integer := 25491;
  constant C_RES2_M_BRANCH : integer := 23713;
  constant C_RES4_M_SKIP   : integer := 18689;
  constant C_RES4_M_BRANCH : integer := 30109;

  -- Ban ghi cau hinh 1 tang (tuong duong 64-bit LUT trong Layer_Config_ROM)
  type t_layer_cfg is record
    h_in       : integer range 1 to 32;
    w_in       : integer range 1 to 32;
    h_out      : integer range 1 to 16;
    w_out      : integer range 1 to 16;
    sh_w_in    : integer range 0 to 5;    -- log2(w_in)
    sh_c_in    : integer range 0 to 5;    -- log2(c_in_pad / 8)
    sh_w_out   : integer range 0 to 4;    -- log2(w_out)
    sh_c_out   : integer range 0 to 5;    -- log2(c_out / 8)
    ic_max     : integer range 0 to 255;  -- C_in - 1 (Std/PW), 0 (DW/GDW)
    k_max      : integer range 0 to 3;    -- kernel_size - 1 (0, 2, 3)
    ocg_max    : integer range 0 to 31;   -- (C_out / 8) - 1
    mac_steps  : integer range 1 to 256;  -- So chu ky MAC / 1 nhom 8 kenh ra
    sh_stride  : integer range 0 to 1;    -- 0: stride=1, 1: stride=2
    pad_val    : integer range 0 to 1;    -- 0 hoac 1
    pe_mode    : std_logic;               -- '0': Std/PW (1B->8), '1': DW/GDW (8B)
    has_prelu  : std_logic;
    has_res    : std_logic;
    res_sel    : std_logic;               -- '0': Stage 2 (L09), '1': Stage 4 (L15)
    save_skip  : std_logic;               -- '1': L06 & L12
    is_l18     : std_logic;               -- '1': tang cuoi L18 xuat Embedding
  end record;

  type t_layer_rom is array (0 to 17) of t_layer_cfg;

  -- Bang cau hinh 18 tang doi chieu 100% voi hardware_export_s2d/quant_params.json
  constant C_LAYER_CONFIG_ROM : t_layer_rom := (
    -- idx 0: L01_stem (Std 3x3, s=2, p=1, In 12->16x32x32, Out 32x16x16, steps=108)
    0  => (32, 32, 16, 16, 5, 1, 4, 2,  11, 2,  3, 108, 1, 1, '0', '1', '0', '0', '0', '0'),
    -- idx 1: L02_dw_stem_dw (DW 3x3, s=1, p=1, 32x16x16 -> 32x16x16, steps=9)
    1  => (16, 16, 16, 16, 4, 2, 4, 2,   0, 2,  3,   9, 0, 1, '1', '1', '0', '0', '0', '0'),
    -- idx 2: L03_dw_stem_pw (PW 1x1, s=1, p=0, 32x16x16 -> 32x16x16, steps=32)
    2  => (16, 16, 16, 16, 4, 2, 4, 2,  31, 0,  3,  32, 0, 0, '0', '0', '0', '0', '0', '0'),
    -- idx 3: L04_s1_exp (PW 1x1, s=1, p=0, 32x16x16 -> 64x16x16, steps=32)
    3  => (16, 16, 16, 16, 4, 2, 4, 3,  31, 0,  7,  32, 0, 0, '0', '1', '0', '0', '0', '0'),
    -- idx 4: L05_s1_dw (DW 3x3, s=2, p=1, 64x16x16 -> 64x8x8, steps=9)
    4  => (16, 16,  8,  8, 4, 3, 3, 3,   0, 2,  7,   9, 1, 1, '1', '1', '0', '0', '0', '0'),
    -- idx 5: L06_s1_pw (PW 1x1, s=1, p=0, 64x8x8 -> 64x8x8, steps=64, SAVE_SKIP)
    5  => ( 8,  8,  8,  8, 3, 3, 3, 3,  63, 0,  7,  64, 0, 0, '0', '0', '0', '0', '1', '0'),
    -- idx 6: L07_s2_exp (PW 1x1, s=1, p=0, 64x8x8 -> 128x8x8, steps=64)
    6  => ( 8,  8,  8,  8, 3, 3, 3, 4,  63, 0, 15,  64, 0, 0, '0', '1', '0', '0', '0', '0'),
    -- idx 7: L08_s2_dw (DW 3x3, s=1, p=1, 128x8x8 -> 128x8x8, steps=9)
    7  => ( 8,  8,  8,  8, 3, 4, 3, 4,   0, 2, 15,   9, 0, 1, '1', '1', '0', '0', '0', '0'),
    -- idx 8: L09_s2_pw (PW 1x1, s=1, p=0, 128x8x8 -> 64x8x8, steps=128, RES2)
    8  => ( 8,  8,  8,  8, 3, 4, 3, 3, 127, 0,  7, 128, 0, 0, '0', '0', '1', '0', '0', '0'),
    -- idx 9: L10_s3_exp (PW 1x1, s=1, p=0, 64x8x8 -> 256x8x8, steps=64)
    9  => ( 8,  8,  8,  8, 3, 3, 3, 5,  63, 0, 31,  64, 0, 0, '0', '1', '0', '0', '0', '0'),
    -- idx 10: L11_s3_dw (DW 3x3, s=2, p=1, 256x8x8 -> 256x4x4, steps=9)
    10 => ( 8,  8,  4,  4, 3, 5, 2, 5,   0, 2, 31,   9, 1, 1, '1', '1', '0', '0', '0', '0'),
    -- idx 11: L12_s3_pw (PW 1x1, s=1, p=0, 256x4x4 -> 128x4x4, steps=256, SAVE_SKIP)
    11 => ( 4,  4,  4,  4, 2, 5, 2, 4, 255, 0, 15, 256, 0, 0, '0', '0', '0', '0', '1', '0'),
    -- idx 12: L13_s4_exp (PW 1x1, s=1, p=0, 128x4x4 -> 256x4x4, steps=128)
    12 => ( 4,  4,  4,  4, 2, 4, 2, 5, 127, 0, 31, 128, 0, 0, '0', '1', '0', '0', '0', '0'),
    -- idx 13: L14_s4_dw (DW 3x3, s=1, p=1, 256x4x4 -> 256x4x4, steps=9)
    13 => ( 4,  4,  4,  4, 2, 5, 2, 5,   0, 2, 31,   9, 0, 1, '1', '1', '0', '0', '0', '0'),
    -- idx 14: L15_s4_pw (PW 1x1, s=1, p=0, 256x4x4 -> 128x4x4, steps=256, RES4)
    14 => ( 4,  4,  4,  4, 2, 5, 2, 4, 255, 0, 15, 256, 0, 0, '0', '0', '1', '1', '0', '0'),
    -- idx 15: L16_conv_sep (PW 1x1, s=1, p=0, 128x4x4 -> 256x4x4, steps=128)
    15 => ( 4,  4,  4,  4, 2, 4, 2, 5, 127, 0, 31, 128, 0, 0, '0', '1', '0', '0', '0', '0'),
    -- idx 16: L17_gdconv (GDW 4x4, s=1, p=0, 256x4x4 -> 256x1x1, steps=16)
    16 => ( 4,  4,  1,  1, 2, 5, 0, 5,   0, 3, 31,  16, 0, 0, '1', '0', '0', '0', '0', '0'),
    -- idx 17: L18_linear_conv (PW 1x1, s=1, p=0, 256x1x1 -> 128x1x1, steps=256, EMB)
    17 => ( 1,  1,  1,  1, 0, 5, 0, 4, 255, 0, 15, 256, 0, 0, '0', '0', '0', '0', '0', '1')
  );

  -- Ham lam tron doi xung khoi 0: SymRoundShift(val, shift)
  function sym_round_shift(val : signed; sh : natural) return signed;

  -- Ham kep bao hoa doi xung [-127, +127]
  function clamp127(val : signed) return signed;

end package tmfn_pkg;

package body tmfn_pkg is

  function sym_round_shift(val : signed; sh : natural) return signed is
    variable v_abs     : unsigned(val'length - 1 downto 0);
    variable v_half    : unsigned(val'length - 1 downto 0);
    variable v_shifted : unsigned(val'length - 1 downto 0);
    variable v_res     : signed(val'length - 1 downto 0);
  begin
    v_half := (others => '0');
    v_half(sh - 1) := '1';
    if val >= 0 then
      v_abs     := unsigned(val);
      v_shifted := shift_right(v_abs + v_half, sh);
      v_res     := signed(v_shifted);
    else
      v_abs     := unsigned(-val);
      v_shifted := shift_right(v_abs + v_half, sh);
      v_res     := -signed(v_shifted);
    end if;
    return v_res;
  end function;

  function clamp127(val : signed) return signed is
    variable v_out : signed(7 downto 0);
  begin
    if val > to_signed(127, val'length) then
      v_out := to_signed(127, 8);
    elsif val < to_signed(-127, val'length) then
      v_out := to_signed(-127, 8);
    else
      v_out := resize(val, 8);
    end if;
    return v_out;
  end function;

end package body tmfn_pkg;
