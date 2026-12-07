--------------------------------------------------------------------------------
-- tmfn_top.vhd - Loi IP muc dinh TinyMobileFaceNet-S2D Accelerator (V2 @ 100 MHz)
-- Tai nguyen tren AMD Spartan-7 XC7S25CSGA225-1:
--   - 10 / 80 DSP48E1 (12.5%): 8 PE (PE_Array_8DSP) + 2 DSP (Post_Proc_2DSP)
--   - 18.0 / 45 RAMB36E1 (40.0%): Ping-Pong (8) + Weight (8) + Param (1) + Skip (1)
--   - Do tre loi: 1,016,652 chu ky ~ 10.17 ms @ 100 MHz (~98.4 FPS compute-only)
--------------------------------------------------------------------------------
library ieee;
use ieee.std_logic_1164.all;

entity tmfn_top is
  port (
    CLK          : in  std_logic;
    Ext_RST_i    : in  std_logic;
    Start_i      : in  std_logic;
    Load_Done_i  : in  std_logic;

    Img_Valid_i  : in  std_logic;
    Img_Data_i   : in  std_logic_vector(63 downto 0);
    Wgt_Valid_i  : in  std_logic;
    Wgt_Data_i   : in  std_logic_vector(63 downto 0);
    Prm_Valid_i  : in  std_logic;
    Prm_Data_i   : in  std_logic_vector(71 downto 0);

    Emb_Addr_i   : in  std_logic_vector(3 downto 0);
    Emb_o        : out std_logic_vector(63 downto 0);
    Layer_Idx_o  : out std_logic_vector(4 downto 0);
    Load_Req_o   : out std_logic;
    Done_o       : out std_logic
  );
end entity tmfn_top;

architecture rtl of tmfn_top is

  -- Tin hieu Control tu Controller
  signal rst_sync    : std_logic;
  signal img_sel     : std_logic;
  signal reg_clr     : std_logic;
  signal pipe_clr    : std_logic;
  signal layer_clr   : std_logic;
  signal layer_inc   : std_logic;
  signal bank_clr    : std_logic;
  signal bank_tgl    : std_logic;
  signal cfg_ld      : std_logic;
  signal coord_clr   : std_logic;
  signal coord_inc   : std_logic;
  signal step_clr    : std_logic;
  signal step_inc    : std_logic;
  signal lane_clr    : std_logic;
  signal lane_inc    : std_logic;
  signal flush_clr   : std_logic;
  signal flush_inc   : std_logic;
  signal pe_clr      : std_logic;
  signal pe_en       : std_logic;
  signal agu_en      : std_logic;
  signal post_en     : std_logic;
  signal pipe_en     : std_logic;
  signal out_we      : std_logic;
  signal skip_we     : std_logic;
  signal emb_we      : std_logic;

  -- Tin hieu Status & Che do tu AGU
  signal bank_sel    : std_logic;
  signal mac_done    : std_logic;
  signal flush2_done : std_logic;
  signal post_done   : std_logic;
  signal flush3_done : std_logic;
  signal layer_done  : std_logic;
  signal all_done    : std_logic;
  signal is_pad_0    : std_logic;
  signal sub_ic_0    : std_logic_vector(2 downto 0);
  signal pe_mode     : std_logic;
  signal has_prelu   : std_logic;
  signal has_res     : std_logic;
  signal res_sel     : std_logic;
  signal save_skip   : std_logic;
  signal is_l18      : std_logic;

  -- Dia chi & Du lieu lien khoi
  signal act_addr    : std_logic_vector(10 downto 0);
  signal out_addr    : std_logic_vector(10 downto 0);
  signal w_addr      : std_logic_vector(11 downto 0);
  signal prm_addr    : std_logic_vector(7 downto 0);
  signal lane_cur    : std_logic_vector(2 downto 0);
  signal ocg_cur     : std_logic_vector(3 downto 0);

  signal act_64b     : std_logic_vector(63 downto 0);
  signal wgt_64b     : std_logic_vector(63 downto 0);
  signal bias_32b    : std_logic_vector(31 downto 0);
  signal m_32b       : std_logic_vector(31 downto 0);
  signal alpha_8b    : std_logic_vector(7 downto 0);
  signal skip_64b    : std_logic_vector(63 downto 0);

  signal a_vec_64b   : std_logic_vector(63 downto 0);
  signal v_m2        : std_logic;
  signal acc_lane    : std_logic_vector(31 downto 0);
  signal q_out       : std_logic_vector(7 downto 0);
  signal lane_d3     : std_logic_vector(2 downto 0);
  signal v_p3        : std_logic;
  signal pack_64b    : std_logic_vector(63 downto 0);

begin

  -- Khoi 10: Controller FSM 16 trang thai & 2-FF Synchronizer
  u_ctrl : entity work.tmfn_controller
    port map (
      CLK         => CLK,
      Ext_RST_i   => Ext_RST_i,
      Start_i     => Start_i,
      Load_Done_i => Load_Done_i,
      Mac_done    => mac_done,
      Flush2_done => flush2_done,
      Post_done   => post_done,
      Flush3_done => flush3_done,
      Layer_done  => layer_done,
      All_done    => all_done,
      Save_skip_i => save_skip,
      Is_L18_i    => is_l18,
      Load_Req_o  => Load_Req_o,
      Done_o      => Done_o,
      RST_sync_o  => rst_sync,
      Img_sel     => img_sel,
      Reg_clr     => reg_clr,
      Pipe_clr    => pipe_clr,
      Layer_clr   => layer_clr,
      Layer_inc   => layer_inc,
      Bank_clr    => bank_clr,
      Bank_tgl    => bank_tgl,
      Cfg_ld      => cfg_ld,
      Coord_clr   => coord_clr,
      Coord_inc   => coord_inc,
      Step_clr    => step_clr,
      Step_inc    => step_inc,
      Lane_clr    => lane_clr,
      Lane_inc    => lane_inc,
      Flush_clr   => flush_clr,
      Flush_inc   => flush_inc,
      PE_clr      => pe_clr,
      PE_en       => pe_en,
      AGU_en      => agu_en,
      Post_en     => post_en,
      Pipe_en     => pipe_en,
      Out_we      => out_we,
      Skip_we     => skip_we,
      Emb_we      => emb_we
    );

  -- Khoi 8: AGU (0 bo nhan), Layer_Config_ROM & 6x Comparators
  u_agu : entity work.tmfn_agu_rom
    port map (
      CLK         => CLK,
      RST_sync    => rst_sync,
      Cfg_ld      => cfg_ld,
      Layer_clr   => layer_clr,
      Layer_inc   => layer_inc,
      Bank_clr    => bank_clr,
      Bank_tgl    => bank_tgl,
      Coord_clr   => coord_clr,
      Coord_inc   => coord_inc,
      Step_clr    => step_clr,
      Step_inc    => step_inc,
      Lane_clr    => lane_clr,
      Lane_inc    => lane_inc,
      Flush_clr   => flush_clr,
      Flush_inc   => flush_inc,
      AGU_en      => agu_en,
      Layer_Idx_o => Layer_Idx_o,
      Bank_sel_o  => bank_sel,
      act_addr    => act_addr,
      out_addr    => out_addr,
      w_addr      => w_addr,
      prm_addr    => prm_addr,
      lane_out    => lane_cur,
      ocg_out     => ocg_cur,
      is_pad_0    => is_pad_0,
      sub_ic_0    => sub_ic_0,
      pe_mode     => pe_mode,
      has_prelu   => has_prelu,
      has_res     => has_res,
      res_sel     => res_sel,
      save_skip   => save_skip,
      is_L18      => is_l18,
      Mac_done    => mac_done,
      Flush2_done => flush2_done,
      Post_done   => post_done,
      Flush3_done => flush3_done,
      Layer_done  => layer_done,
      All_done    => all_done
    );

  -- Khoi 1-4: He thong 4 bo nho noi BRAM (18.0 RAMB36E1, No-Reset)
  u_bram : entity work.tmfn_bram_subsys
    port map (
      CLK         => CLK,
      Bank_sel    => bank_sel,
      Img_sel     => img_sel,
      Img_Valid_i => Img_Valid_i,
      Img_Data_i  => Img_Data_i,
      img_wr_clr  => reg_clr,
      Wgt_Valid_i => Wgt_Valid_i,
      Wgt_Data_i  => Wgt_Data_i,
      w_wr_clr    => cfg_ld,
      Prm_Valid_i => Prm_Valid_i,
      Prm_Data_i  => Prm_Data_i,
      p_wr_clr    => cfg_ld,
      Out_we      => out_we,
      Skip_we     => skip_we,
      Pack_64b    => pack_64b,
      act_addr    => act_addr,
      out_addr    => out_addr,
      w_addr      => w_addr,
      prm_addr    => prm_addr,
      Act_64b     => act_64b,
      Wgt_64b     => wgt_64b,
      Bias_32b    => bias_32b,
      M_32b       => m_32b,
      Alpha_8b    => alpha_8b,
      Skip_64b    => skip_64b
    );

  -- Khoi 5: Data Router Mux & Pipe_Delay_Reg (Tang M2)
  u_router : entity work.tmfn_data_router
    port map (
      CLK       => CLK,
      RST_sync  => rst_sync,
      Pipe_clr  => pipe_clr,
      Act_64b   => act_64b,
      AGU_en    => agu_en,
      is_pad_0  => is_pad_0,
      sub_ic_0  => sub_ic_0,
      pe_mode   => pe_mode,
      a_vec_64b => a_vec_64b,
      v_m2      => v_m2
    );

  -- Khoi 6: PE_Array_8DSP (8 DSP48E1, Pipeline MREG -> PREG)
  u_pe : entity work.tmfn_pe_array_8dsp
    port map (
      CLK        => CLK,
      PE_clr     => pe_clr,
      PE_en      => pe_en,
      v_m2       => v_m2,
      a_vec_64b  => a_vec_64b,
      Wgt_64b    => wgt_64b,
      lane_sel   => lane_cur,
      acc_lane_o => acc_lane
    );

  -- Khoi 7: Post_Proc_2DSP (2 DSP48E1 + ~40 LUT, Pipeline 4 tang Bit-Exact)
  u_post : entity work.tmfn_post_proc_2dsp
    port map (
      CLK       => CLK,
      RST_sync  => rst_sync,
      Pipe_clr  => pipe_clr,
      Post_en   => post_en,
      Pipe_en   => pipe_en,
      has_prelu => has_prelu,
      has_res   => has_res,
      res_sel   => res_sel,
      acc_in    => acc_lane,
      lane_in   => lane_cur,
      Bias_32b  => bias_32b,
      M_32b     => m_32b,
      Alpha_8b  => alpha_8b,
      Skip_64b  => skip_64b,
      q_out     => q_out,
      lane_d3   => lane_d3,
      v_p3      => v_p3
    );

  -- Khoi 9: Out_Pack_Reg (64-bit) & Emb_Out_Buf (128 B Distributed LUTRAM)
  u_pack : entity work.tmfn_out_pack
    port map (
      CLK        => CLK,
      v_p3       => v_p3,
      Emb_we     => emb_we,
      q_out      => q_out,
      lane_d3    => lane_d3,
      ocg_in     => ocg_cur,
      Emb_Addr_i => Emb_Addr_i,
      Pack_64b   => pack_64b,
      Emb_o      => Emb_o
    );

end architecture rtl;
