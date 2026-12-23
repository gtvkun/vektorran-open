"""Non-Terrestrial Network (NTN) support: satellite beams as cells (``docs/specs/ntn.md``).

Plugin-style components of the existing kinds, so that a terrestrial run is untouched:

* ``deployment/ntn_beams`` — hexagonal beam grid (UV plane or ground) of one LEO/GEO satellite
  (TR 38.821 §6.1.1.1, Tables 6.1.1.1-1/-2/-6);
* ``antenna/ntn_satellite`` — satellite Bessel pattern (TR 38.811 §6.4.1) + handheld/VSAT UE gain
  (TR 38.821 Table 6.1.1.1-3);
* ``los/ntn_38811``, ``pathloss/ntn_38811``, ``shadowing/ntn_38811`` — elevation-dependent LOS
  probability, free-space + clutter + gas + scintillation loss and shadow fading (TR 38.811 §6.6);
* ``fading/ntn_tdl`` — NTN-TDL-A..D profiles (TR 38.811 §6.9.2) on the TDL engine;
* ``mobility/ntn_earth_moving`` — Earth-moving beams as a ground drift in the satellite frame;
* ``harq/nr_ntn`` and ``csi/ntn_delayed`` — K_offset timing and HARQ feedback disabling
  (TS 38.213 §9.2.3, TS 38.300 §16.14, TR 38.821 §6.2/§7.2).

Geometry convention (:mod:`vektorran.ntn.geometry`): the plane coordinates are an azimuthal
equidistant projection of a spherical Earth centred on the satellite nadir, which sits at the
origin; every beam is a cell placed at the satellite position ``(0, 0, h_sat)``. The planar
distance the engine computes between a cell and a UE is therefore the exact great-circle ground
distance from the nadir, from which every NTN component recovers the exact slant range,
elevation and nadir angle.

PT-BR: Suporte a Redes Não Terrestres (NTN): feixes de satélite como células (``docs/specs/ntn.md``).

Componentes no estilo plugin dos kinds existentes, de modo que uma execução terrestre não muda:

* ``deployment/ntn_beams`` — grade hexagonal de feixes (plano UV ou solo) de um satélite LEO/GEO
  (TR 38.821 §6.1.1.1, Tabelas 6.1.1.1-1/-2/-6);
* ``antenna/ntn_satellite`` — padrão de Bessel do satélite (TR 38.811 §6.4.1) + ganho do UE handheld/VSAT
  (TR 38.821 Tabela 6.1.1.1-3);
* ``los/ntn_38811``, ``pathloss/ntn_38811``, ``shadowing/ntn_38811`` — probabilidade de LOS, perda de espaço
  livre + clutter + gases + cintilação e sombreamento dependentes da elevação (TR 38.811 §6.6);
* ``fading/ntn_tdl`` — perfis NTN-TDL-A..D (TR 38.811 §6.9.2) sobre o motor TDL;
* ``mobility/ntn_earth_moving`` — feixes que se movem com o satélite como deriva no referencial do satélite;
* ``harq/nr_ntn`` e ``csi/ntn_delayed`` — temporização K_offset e desabilitação do feedback de HARQ
  (TS 38.213 §9.2.3, TS 38.300 §16.14, TR 38.821 §6.2/§7.2).

Convenção de geometria (:mod:`vektorran.ntn.geometry`): as coordenadas do plano são uma projeção azimutal
equidistante de uma Terra esférica centrada no nadir do satélite, que fica na origem; todo feixe é uma célula
posta na posição do satélite ``(0, 0, h_sat)``. A distância planar que o motor calcula entre uma célula e um UE
é então a distância exata sobre o grande círculo a partir do nadir, da qual todo componente NTN recupera a
distância oblíqua, a elevação e o ângulo de nadir exatos.
"""
