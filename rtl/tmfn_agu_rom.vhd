--------------------------------------------------------------------------------
-- tmfn_agu_rom.vhd - Khoi 8: AGU (0 bo nhan), Layer_Config_ROM & 6x Comparators
-- Chuc nang:
--   - Luu bang cau hinh 18 tang (LUT phan tan, 0 BRAM)
--   - Quan ly toan bo bo dem toa do (Layer_idx, oh, ow, ocg, step, ic, kw, kh, lane, flush)
--   - Sinh dia chi HWC-8 bang dich bit thuan (0 DSP), tai dung w_addr theo tung pixel (oh,ow)
--   - Xuat 6 co trang thai: Mac_done, Flush2_done, Post_done, Flush3_done, Layer_done, All_done
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.tmfn_pkg.all;

entity tmfn_agu_rom is
  port (
    CLK          : in  std_logic;
    RST_sync     : in  std_logic;
    Cfg_ld       : in  std_logic;
    Layer_clr    : in  std_logic;
    Layer_inc    : in  std_logic;
    Bank_clr     : in  std_logic;
    Bank_tgl     : in  std_logic;
    Coord_clr    : in  std_logic;
    Coord_inc    : in  std_logic;
    Step_clr     : in  std_logic;
    Step_inc     : in  std_logic;
    Lane_clr     : in  std_logic;
    Lane_inc     : in  std_logic;
    Flush_clr    : in  std_logic;
    Flush_inc    : in  std_logic;
    AGU_en       : in  std_logic;

    Layer_Idx_o  : out std_logic_vector(4 downto 0);
    Bank_sel_o   : out std_logic;
    act_addr     : out std_logic_vector(10 downto 0);
    out_addr     : out std_logic_vector(10 downto 0);
    w_addr       : out std_logic_vector(11 downto 0);
    prm_addr     : out std_logic_vector(7 downto 0);
    lane_out     : out std_logic_vector(2 downto 0);
    ocg_out      : out std_logic_vector(3 downto 0);

    is_pad_0     : out std_logic;
    sub_ic_0     : out std_logic_vector(2 downto 0);
    pe_mode      : out std_logic;
    has_prelu    : out std_logic;
    has_res      : out std_logic;
    res_sel      : out std_logic;
    save_skip    : out std_logic;
    is_L18       : out std_logic;

    Mac_done     : out std_logic;
    Flush2_done  : out std_logic;
    Post_done    : out std_logic;
    Flush3_done  : out std_logic;
    Layer_done   : out std_logic;
    All_done     : out std_logic
  );
end entity tmfn_agu_rom;

architecture rtl of tmfn_agu_rom is

  signal layer_idx_r  : integer range 0 to 17 := 0;
  signal cfg_r        : t_layer_cfg := C_LAYER_CONFIG_ROM(0);
  signal bank_sel_r   : std_logic := '0';

  signal oh_r         : integer range 0 to 15 := 0;
  signal ow_r         : integer range 0 to 15 := 0;
  signal ocg_r        : integer range 0 to 31 := 0;
  signal layer_done_q : std_logic := '0';

  signal step_r       : integer range 0 to 255 := 0;
  signal ic_r         : integer range 0 to 255 := 0;
  signal kw_r         : integer range 0 to 3 := 0;
  signal kh_r         : integer range 0 to 3 := 0;

  signal lane_r       : integer range 0 to 7 := 0;
  signal flush_r      : integer range 0 to 3 := 0;
  signal w_addr_r     : unsigned(11 downto 0) := (others => '0');

begin

  p_counters : process(CLK)
  begin
    if rising_edge(CLK) then
      if RST_sync = '1' then
        layer_idx_r  <= 0;
        cfg_r        <= C_LAYER_CONFIG_ROM(0);
        bank_sel_r   <= '0';
        oh_r         <= 0;
        ow_r         <= 0;
        ocg_r        <= 0;
        layer_done_q <= '0';
        step_r       <= 0;
        ic_r         <= 0;
        kw_r         <= 0;
        kh_r         <= 0;
        lane_r       <= 0;
        flush_r      <= 0;
        w_addr_r     <= (others => '0');
      else
        -- 1. Bo dem chi so tang & Bank_sel
        if Layer_clr = '1' then
          layer_idx_r <= 0;
        elsif Layer_inc = '1' and layer_idx_r < 17 then
          layer_idx_r <= layer_idx_r + 1;
        end if;

        if Bank_clr = '1' then
          bank_sel_r <= '0';
        elsif Bank_tgl = '1' then
          bank_sel_r <= not bank_sel_r;
        end if;

        -- 2. Nap thanh ghi cau hinh tu Layer_Config_ROM
        if Cfg_ld = '1' then
          cfg_r <= C_LAYER_CONFIG_ROM(layer_idx_r);
        end if;

        -- 3. Bo dem toa do dau ra (oh, ow ngoai; ocg trong de tai dung Weight 0 bo nhan)
        if Coord_clr = '1' then
          oh_r         <= 0;
          ow_r         <= 0;
          ocg_r        <= 0;
          layer_done_q <= '0';
        elsif Coord_inc = '1' then
          if ocg_r = cfg_r.ocg_max then
            ocg_r <= 0;
            if ow_r = cfg_r.w_out - 1 then
              ow_r <= 0;
              if oh_r = cfg_r.h_out - 1 then
                oh_r         <= 0;
                layer_done_q <= '1';
              else
                oh_r <= oh_r + 1;
              end if;
            else
              ow_r <= ow_r + 1;
            end if;
          else
            ocg_r <= ocg_r + 1;
          end if;
        end if;

        -- 4. Con tro dia chi trong so w_addr (0 bo nhan: reset dau tang & dau moi pixel (oh,ow))
        if Cfg_ld = '1' then
          w_addr_r <= (others => '0');
        elsif Coord_inc = '1' and ocg_r = cfg_r.ocg_max then
          w_addr_r <= (others => '0');
        elsif AGU_en = '1' then
          w_addr_r <= w_addr_r + 1;
        end if;

        -- 5. Bo dem buoc MAC (ic trong, kw giua, kh ngoai)
        if Step_clr = '1' then
          step_r <= 0;
          ic_r   <= 0;
          kw_r   <= 0;
          kh_r   <= 0;
        elsif Step_inc = '1' then
          if step_r < cfg_r.mac_steps - 1 then
            step_r <= step_r + 1;
          end if;
          if ic_r = cfg_r.ic_max then
            ic_r <= 0;
            if kw_r = cfg_r.k_max then
              kw_r <= 0;
              if kh_r < cfg_r.k_max then
                kh_r <= kh_r + 1;
              end if;
            else
              kw_r <= kw_r + 1;
            end if;
          else
            ic_r <= ic_r + 1;
          end if;
        end if;

        -- 6. Bo dem lan hau xu ly (0..7) va xa ong Flush (0..3)
        if Lane_clr = '1' then
          lane_r <= 0;
        elsif Lane_inc = '1' and lane_r < 7 then
          lane_r <= lane_r + 1;
        end if;

        if Flush_clr = '1' then
          flush_r <= 0;
        elsif Flush_inc = '1' and flush_r < 3 then
          flush_r <= flush_r + 1;
        end if;
      end if;
    end if;
  end process;

  -- Sinh dia chi HWC-8 bang dich bit thuan (0 bo nhan)
  p_addr : process(oh_r, ow_r, ocg_r, kh_r, kw_r, ic_r, cfg_r)
    variable v_ih      : integer range -2 to 35;
    variable v_iw      : integer range -2 to 35;
    variable v_pad     : std_logic;
    variable v_ic_u    : unsigned(7 downto 0);
    variable v_act_icg : unsigned(10 downto 0);
    variable v_ih_u    : unsigned(10 downto 0);
    variable v_iw_u    : unsigned(10 downto 0);
    variable v_act_a   : unsigned(10 downto 0);
    variable v_oh_u    : unsigned(10 downto 0);
    variable v_ow_u    : unsigned(10 downto 0);
    variable v_ocg_u   : unsigned(10 downto 0);
    variable v_out_a   : unsigned(10 downto 0);
  begin
    if cfg_r.sh_stride = 1 then
      v_ih := (oh_r * 2) + kh_r - cfg_r.pad_val;
      v_iw := (ow_r * 2) + kw_r - cfg_r.pad_val;
    else
      v_ih := oh_r + kh_r - cfg_r.pad_val;
      v_iw := ow_r + kw_r - cfg_r.pad_val;
    end if;

    if (v_ih < 0) or (v_ih >= cfg_r.h_in) or (v_iw < 0) or (v_iw >= cfg_r.w_in) then
      v_pad := '1';
    else
      v_pad := '0';
    end if;

    v_ic_u   := to_unsigned(ic_r, 8);
    sub_ic_0 <= std_logic_vector(v_ic_u(2 downto 0));
    is_pad_0 <= v_pad;

    if v_pad = '1' then
      act_addr <= (others => '0');
    else
      v_ih_u := to_unsigned(v_ih, 11);
      v_iw_u := to_unsigned(v_iw, 11);
      if cfg_r.pe_mode = '0' then
        v_act_icg := resize(v_ic_u(7 downto 3), 11);
      else
        v_act_icg := to_unsigned(ocg_r, 11);
      end if;
      v_act_a  := shift_left(shift_left(v_ih_u, cfg_r.sh_w_in) + v_iw_u, cfg_r.sh_c_in) + v_act_icg;
      act_addr <= std_logic_vector(v_act_a);
    end if;

    v_oh_u   := to_unsigned(oh_r, 11);
    v_ow_u   := to_unsigned(ow_r, 11);
    v_ocg_u  := to_unsigned(ocg_r, 11);
    v_out_a  := shift_left(shift_left(v_oh_u, cfg_r.sh_w_out) + v_ow_u, cfg_r.sh_c_out) + v_ocg_u;
    out_addr <= std_logic_vector(v_out_a);
  end process;

  -- Cac ngo ra dia chi, che do tang va 6 co so sanh Status
  Layer_Idx_o <= std_logic_vector(to_unsigned(layer_idx_r, 5));
  Bank_sel_o  <= bank_sel_r;
  w_addr      <= std_logic_vector(w_addr_r);
  prm_addr    <= std_logic_vector(to_unsigned(ocg_r, 5)) & std_logic_vector(to_unsigned(lane_r, 3));
  lane_out    <= std_logic_vector(to_unsigned(lane_r, 3));
  ocg_out     <= std_logic_vector(to_unsigned(ocg_r mod 16, 4));

  pe_mode     <= cfg_r.pe_mode;
  has_prelu   <= cfg_r.has_prelu;
  has_res     <= cfg_r.has_res;
  res_sel     <= cfg_r.res_sel;
  save_skip   <= cfg_r.save_skip;
  is_L18      <= cfg_r.is_l18;

  Mac_done    <= '1' when step_r = cfg_r.mac_steps - 1 else '0';
  Flush2_done <= '1' when flush_r = 1 else '0';
  Post_done   <= '1' when lane_r = 7 else '0';
  Flush3_done <= '1' when flush_r = 2 else '0';
  Layer_done  <= layer_done_q;
  All_done    <= '1' when layer_idx_r = 17 else '0';

end architecture rtl;
