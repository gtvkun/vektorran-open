# Conferência com as normas (itens CONFERIR)

As especificações em `docs/specs/` marcavam com **CONFERIR** cada valor escrito sem a norma
exata em mãos, ou que era uma escolha de engenharia. Esta página lista cada um desses itens, o
resultado da conferência contra fontes primárias públicas e se o código precisa mudar.

Status: **confirmado** (valor correto), **corrigido** (valor ou referência alterados na
especificação), **em aberto** (nenhuma fonte primária pública decide; o valor fica como
parâmetro documentado).

Resumo: 83 itens: 58 confirmados, 23 corrigidos, 2 em aberto (o documento O-RAN de temporização dos laços, itens 39 e 51). As mudanças de código marcadas
com **sim** estão aplicadas (veja a lista de mudanças de código abaixo).

Fontes usadas (todas públicas): 3GPP TS 38.211 V17.4.0, TS 38.214 V17.5.0, TS 38.101-1/-2
V17.7.0, TS 38.331 V17.3.0, TS 38.133 V17.7.0, TS 38.321/38.322/38.323 (Rel-17), TS 36.101
V17.8.0, TS 23.501 V17.7.0 e V19.5.0, TR 38.901 V17.0.0, TR 36.873 V12.7.0, TR 36.814 V9.0.0,
TR 36.839 V11.1.0, TR 36.872 V12.1.0, TR 36.889 V13.0.0, TR 38.838 V17.0.0, TR 37.910 V16.1.0,
TS 28.312 V18.6.0; TDocs do 3GPP R1-165974, R1-165975 (RAN1#85) e R1-1700990 (NR AH#1);
ITU-R M.2412-0, M.2410-0, M.2135-1; IEEE 802.16m-08/004r5 (EMD); NGMN Radio Access
Performance Evaluation Methodology v1.0 (2008); os artigos de periódicos citados. Os itens 31, 33–35 usam também
pontos de referência simulados pelo projeto com a biblioteca aberta Sionna 2.2.1 (Hoydis et al., arXiv:2203.11854,
Apache-2.0) como ferramenta externa; os itens 67–68 usam estudos de sensibilidade do próprio projeto em `validation/`.

| # | Especificação | Item | Status | Valor | Fonte | Mudança no código |
|---|---|---|---|---|---|---|
| 1 | antenna | codebook Tipo I Tab. 5.2.2.2.1-1/-2/-3 (i13 → k1, k2) | confirmado | como na especificação | TS 38.214 V17.5.0 §5.2.2.2.1 | não |
| 2 | antenna | módulo N1O1 em l′ | corrigido (justificativa) | a TS não limita i11; o módulo é exato porque v_{l,m} tem período N1O1 | TS 38.214 V17.5.0 §5.2.2.2.1, eq. de v_{l,m} | não |
| 3 | calibration | títulos e reunião de R1-165974/-165975/-1700990 | corrigido | RAN1#85 (não #86); R1-1700990 no NR AH#1 (jan. 2017) | os TDocs; TR 38.901 §7.8 | não |
| 4 | calibration | curvas de referência precisam ser digitalizadas | corrigido | as CDFs vêm em anexos `.xlsx` | mesmos TDocs | não |
| 5 | calibration | número de realizações (drops) | confirmado (não especificado) | cada empresa escolheu o seu; decisão do projeto | R1-165974/-165975, TR 38.901 §7.8 | não |
| 6 | calibration | critério de aceitação | confirmado (não especificado) | o 3GPP não tem critério numérico; decisão do projeto | R1-165974/-165975 | não |
| 7 | calibration | orientação do UT Ω_α ~ U[0, 360°], β = 90°, γ = 0 | confirmado | aplicar literalmente com a rotação do §7.1.3 | TR 38.901 V17.0.0 Tab. 7.8-2 | não |
| 8 | calibration | mínimos de eficiência espectral do IMT-2020 | confirmado | pico/média/percentil 5 como na especificação | ITU-R M.2410-0 Tab. 1, 2 | não |
| 9 | calibration | referências M.2412-0 / M.2410-0 | confirmado | 10/2017 e 11/2017 | ITU-R | não |
| 10 | calibration | versão do TR 37.910 | confirmado | V16.1.0 (2020-11) | 3GPP | não |
| 11 | csi_harq_la | atraso entre medição e uso da CSI | corrigido | 4·2^μ slots (4 ms), não 4 slots | TS 38.214 V17.5.0 §5.2.2.5 (n_CSI_ref), §5.4 Tab. 5.4-1/-2 | **sim** |
| 12 | csi_harq_la | tabela de tamanho de sub-banda | confirmado | 24–72: 4/8; 73–144: 8/16; 145–275: 16/32 | TS 38.214 V17.5.0 Tab. 5.2.1.4-2 | não |
| 13 | csi_harq_la | tabela de offset de CQI diferencial | confirmado | 0→0, 1→1, 2→≥2, 3→≤−1 | TS 38.214 V17.5.0 Tab. 5.2.2.1-1 | não |
| 14 | csi_harq_la | K1 = 2 slots vs N1 | confirmado | N1 (cap. 1) < 2 slots para μ = 0..3 | TS 38.214 V17.5.0 Tab. 5.3-1 | não |
| 15 | csi_harq_la | regras de MCS na retransmissão | confirmado | a regra de descarte de 0,95 vale só para transmissões iniciais; a regra de retx é modelagem | TS 38.214 V17.5.0 §5.1.3.1 | não |
| 16 | deployment | 10 UEs por TRxP | confirmado | todos os ambientes de teste (mMTC/URLLC: só CDF de SINR) | ITU-R M.2412-0 Tab. 5a–5e | não |
| 17 | deployment | altura do UE h = 3(n_fl − 1) + 1,5 | confirmado | como na especificação | TR 36.873 V12.7.0 Tab. 6-1 | não |
| 18 | deployment | N_fl ~ U{4..8} | confirmado | como na especificação | TR 36.873 V12.7.0 Tab. 6-1 | não |
| 19 | deployment | velocidade do UE em RMa | confirmado | TR 38.901 omisso; M.2412: 3 km/h indoor, 120 km/h em carro | M.2412-0 Tab. 5c | não |
| 20 | deployment | altura de 1,5 m do UE InH na M.2412 | confirmado | 1,5 m (TR 38.901: 1 m) | M.2412-0 Tab. 5a | não |
| 21 | deployment | numeração das tabelas da M.2412 | corrigido | Tab. 5a–5e (o texto diz 8-2..8-4) | M.2412-0 §8.4 | **sim** (referências) |
| 22 | deployment | fração O2I de alta perda no Dense Urban | corrigido | 20 % alta perda, 80 % baixa perda | M.2412-0 Tab. 5b | **sim** |
| 23 | deployment | fração indoor e velocidades do UMa-URLLC | corrigido | 80 % outdoor / 20 % indoor; 30 km/h outdoor, 3 km/h indoor | M.2412-0 Tab. 5e | sem preset no código |
| 24 | deployment | UEs por TRxP no UMa-mMTC | corrigido | 10 (para a CDF de SINR) | M.2412-0 Tab. 5d | sem preset no código |
| 25 | fading | unidades do offset de ZOD em RMa | confirmado | arctan em rad convertido para graus | TR 38.901 V17.0.0 Tab. 7.5-9, eq. 7.5-19 | não |
| 26 | fading | N usado em C_φ | confirmado | N da tabela de parâmetros (antes da poda) | TR 38.901 V17.0.0 §7.5 passo 6 | não |
| 27 | fading | matrizes de correlação com dupla polarização | corrigido | copolar α^{((i−j)/(N−1))²}; R = P(R_BS ⊗ Γ ⊗ R_UE)Pᵀ com γ | TS 36.101 V17.8.0 Anexo B.2.3, B.2.3A | só docstring |
| 28 | link_abstraction | figura de ruído do UE por cenário | corrigido | 9 dB (calibração 38.901); IMT-2020: 7 dB (≤ 6 GHz), 10 dB (30/70 GHz) | TR 38.901 Tab. 7.8-1; M.2412-0 Tab. 5 | só presets |
| 29 | link_abstraction | mapeamento Gray das QAM do NR | confirmado | Gray por eixo | TS 38.211 V17.4.0 §5.1.3–5.1.5 | não |
| 30 | link_abstraction | J(·) e coeficientes de MI de 16/64QAM | corrigido | eq. (52) e valores da Tab. 29 do EMD | IEEE 802.16m-08/004r5 §4.3.2 | não (não está no código) |
| 31 | link_abstraction | gap de implementação analítico de 1 dB | confirmado | Δ ajustado 0,72–1,22 dB (média 0,96) em 28 casos LDPC do NR, R ≥ 251/1024 (taxas menores não validadas); erro da SNR@BLER 10 % com 1 dB dentro de ±0,28 dB | pontos de referência Sionna 2.2.1, `validation/link_abstraction_check.py`; [link_abstraction §6.5](specs/link_abstraction.pt.md) | não (marcador removido) |
| 32 | link_abstraction | API TBEncoder do Sionna | confirmado | `sionna.phy.nr.TBEncoder` (1.x), `sionna.nr` (0.x) | documentação do Sionna | não (o script aceita as duas; remover a linha CONFERIR) |
| 33 | link_abstraction | custo de geração das tabelas de BLER | confirmado (medido) | 8,2–11,3 µs por bit codificado em CPU (mediana 8,9, 4 threads, sem carga); curveset completo do §6.1 ≈ 6,7·10⁴ CPU-h (≈ 1,4·10⁴ com `cb_approx`), grade reduzida ≈ 520 CPU-h: precisa de GPU | pontos de referência Sionna 2.2.1, `validation/link_abstraction_check.py`; [link_abstraction §6.5](specs/link_abstraction.pt.md), `timing.csv` | não |
| 34 | link_abstraction | offsets Δ(modcod) | confirmado (desnecessário) | Δ por Qm 0,98/0,94/0,92/0,98 dB; uma tabela Δ(Qm) só leva o erro máximo de 0,26 a 0,23 dB (dispersão, não tendência) | pontos de referência Sionna 2.2.1, `validation/link_abstraction_check.py`; [link_abstraction §6.5](specs/link_abstraction.pt.md) | não |
| 35 | link_abstraction | inclinação para blocos curtos | corrigido | a curva analítica é *mais íngreme*, não menos: largura SNR(10 %)−SNR(50 %) da referência 1,03–1,70× a analítica (média 1,20) com 1, 4 e 16 PRB; ≤ 0,3 dB em BLER 1 % com Δ = 1 dB (extrapolação probit em 18 de 28 casos); sem correção | pontos de referência Sionna 2.2.1, `validation/link_abstraction_check.py`; [link_abstraction §6.5](specs/link_abstraction.pt.md) | só a especificação |
| 36 | link_abstraction | detalhes do recurso de referência de CSI | confirmado | como na especificação | TS 38.214 V17.5.0 §5.2.2.5 | não |
| 37 | llm_mcp | API `FastMCP` | confirmado | `mcp.server.fastmcp.FastMCP` | SDK Python do MCP | não |
| 38 | llm_mcp | versão do protocolo MCP | confirmado | 2025-06-18 ou posterior (atual 2026-07-28) | especificação do MCP | não |
| 39 | llm_mcp | documento O-RAN de temporização dos laços | em aberto | RT < 10 ms, near-RT 10 ms–1 s, non-RT > 1 s (fontes secundárias) | documentos O-RAN.WG1 exigem aceitar licença; propositalmente não baixados (o projeto não aceita essa licença em nome dos contribuidores) | — |
| 40 | llm_mcp | título da TS 28.312 | confirmado | "Intent driven management services for mobile networks" | TS 28.312 V18.6.0 | não |
| 41 | mobility | velocidades do Dense Urban | confirmado | 3 km/h indoor, 30 km/h em carro | M.2412-0 Tab. 5b | só descrições |
| 42 | pathloss_los | PL1(d_BP) em P-15 | confirmado | como na especificação | TR 38.901 V17.0.0 Tab. 7.4.1-1 | não |
| 43 | pathloss_los | constantes do LOS suave | confirmado | 1/2 + (1/π)·arctan(20·(G + F(d))/λ) | TR 38.901 V17.0.0 eq. 7.6-18 | não (remover marcador) |
| 44 | pathloss_los | σ_SF do O2I no modo de larga escala | corrigido (decisão) | valor O2I da Tab. 7.5-6 (UMa/UMi 7 dB, RMa 8 dB; não InH) em todos os modos: o único σ_SF O2I da TR; o §7.4.3.1 soma a perda O2I a uma única realização de SF por enlace; a Tab. 7.4.3-3 também substitui o σ externo para O2I. Os kinds de sombreamento já sorteavam assim | TR 38.901 V17.0.0 §7.4.3.1, Tab. 7.4.1-1, 7.4.3-3, 7.5-6 | **sim** (só o default do auxiliar de `pathloss`; resultados do motor inalterados) |
| 45 | phy_tables | μ = 5, 6 | confirmado | presentes | TS 38.211 V17.4.0 Tab. 4.2-1 | não |
| 46 | phy_tables | N_RB de 35/45 MHz | confirmado | a tabela inteira confere | TS 38.101-1 V17.7.0 Tab. 5.3.2-1 | não |
| 47 | phy_tables | N_RB da FR2 | confirmado | 60 kHz: 66/132/264; 120 kHz: 32/66/132/264 | TS 38.101-2 V17.7.0 Tab. 5.3.2-1 | não |
| 48 | phy_tables | tamanhos de RBG | confirmado | como na especificação | TS 38.214 V17.5.0 Tab. 5.1.2.2.1-1 | não |
| 49 | phy_tables | tabela 4 de CQI/MCS (1024QAM) | confirmado (escopo) | existe (Tab. 5.2.2.1-5, 5.1.3.1-4); excluída por escopo | TS 38.214 V17.5.0 | não |
| 50 | rl | orçamento de inferência em tempo real | confirmado (projeto) | escolha de engenharia, sem valor normativo | — | não |
| 51 | rl | documentos dos WGs do O-RAN | em aberto | como o item 39 | — | — |
| 52 | rl | versões mínimas das bibliotecas | corrigido | especificação alinhada ao `pyproject.toml` (gymnasium ≥ 0.29, SB3 ≥ 2.2) | `pyproject.toml` | não |
| 53 | rl | ano de Comşa et al. | confirmado | IEEE TNSM 15(4):1661–1675, 2018 | doi:10.1109/TNSM.2018.2863563 | não |
| 54 | rrm | amostragem L1 de 40 ms | confirmado (engenharia) | 5 amostras por período de 200 ms com SMTC de 40 ms | TS 38.133 V17.7.0 §9.2.5 | não |
| 55 | rrm | período de referência L3 de 200 ms | confirmado | um período L1 intrafrequência (FR1, sem DRX) | TS 38.331 V17.3.0 §5.5.3.2; TS 38.133 Tab. 9.2.5.2-1 | não |
| 56 | rrm | faixa do CIO | confirmado | Q-OffsetRange, discreto −24..24 dB | TS 38.331 V17.3.0 | só descrição |
| 57 | rrm | atrasos de relatório / preparação | corrigido | relatório + preparação = 50 ms (preparação 30 → 40) | TR 36.839 V11.1.0 Tab. 5.2.4.1 | **sim** |
| 58 | rrm | interrupção do HO | corrigido | fórmula confirmada; padrão 30 → 40 ms | TS 38.133 V17.7.0 §6.1.1.2.2; TR 36.839 Tab. 5.2.4.1 | **sim** |
| 59 | rrm | Qout/Qin do RLM e janelas | confirmado | BLER 10 %/2 %; −8/−6 dB; 200/100 ms | TS 38.133 Tab. 8.1.1-1, 8.1.2.2-1; TR 36.839 Tab. 5.2.1.3.1 | não |
| 60 | rrm | padrões dos temporizadores de RLF | confirmado | T310 1000 ms, N310 1, N311 1, T311 30 s | TS 38.331 V17.3.0 §9.2.3 | não |
| 61 | rrm | janela de pingue-pongue | confirmado | 1 s | TR 36.839 V11.1.0 §5.2.2 | não |
| 62 | schedulers | autoria e forma do EXP/PF | confirmado | Rhee, Holtzman, Kim, VTC 2003-Spring | doi:10.1109/VETECS.2003.1207583 | não |
| 63 | schedulers | constantes da regra EXP | corrigido | a_u = 6/τ_u (faixa 5/τ..10/τ), sem o fator 0,99 | Sadiq, Madan, Sampath 2009 §4.2.2; Piro et al. 2011 Tab. III | **sim** |
| 64 | schedulers | constantes da regra LOG | corrigido | a_u = 5/τ_u, c = 1,1, sem o fator 0,99 | idem | **sim** |
| 65 | schedulers | tratamento de NRT no EXP/PF | confirmado (desvio) | simplificação documentada | Rhee et al. 2003 | não |
| 66 | schedulers | coeficientes do FLS | corrigido | c(0) = 0, c(n) = 1 − (n−1)/M, M = τ/T_f − 1 | Piro et al., IEEE TMM 13(5), 2011, eqs. (4)–(11) | opcional |
| 67 | schedulers | ε padrão do SUS | corrigido (ajustável) | sem valor padronizado; 0,4 mantido (a especificação dizia 0,3, alinhada ao código); estudo de sensibilidade em 4T2R Tipo I: nenhum ε supera o SU, 0,4 mantém o percentil 5 a menos de 1 % do SU (−2,35 % de vazão de célula) | Yoo & Goldsmith, JSAC 24(3), 2006; Wang, Samarasinghe, Evans, arXiv:1412.0883; `validation/sus_epsilon_study.py` | só a especificação |
| 68 | schedulers | NOMA FTPA α_F = 0,4 | confirmado (ajustável) | sem valor do 3GPP; 0,4 é o meio da faixa 0,3–0,5 em que tanto a taxa soma do par (+18 %) quanto o UE fraco (+12 %) ganham sobre o OMA | Saito et al. 2013; Benjebbour et al. 2013; `validation/noma_ftpa_study.py` | não (PF-NOMA não implementado) |
| 69 | schedulers | licença do SCIP | confirmado | Apache-2.0 desde a 8.0.3 (2022-11-04) | scipopt.org | não |
| 70 | schedulers | versão mínima do cvxpy | corrigido | ≥ 1.6 (HiGHS nativo) | notas de versão do CVXPY | **sim** (pyproject) |
| 71 | shadowing | fonte do 0,5 entre sítios | corrigido | TR 36.814 (não M.2135-1); padrão 0 confirmado | TR 36.814 V9.0.0 Tab. A.2.1.1.2-3; TR 38.901 §7.5 passo 4 | não |
| 72 | shadowing | derivação espectral | confirmado | verificação analítica | — | não |
| 73 | traffic_qos | tamanhos de cabeçalho PDCP/RLC/MAC | confirmado | como na especificação | TS 38.323 §6.2.2, TS 38.322 §6.2.2, TS 38.321 §6.1.2 | não |
| 74 | traffic_qos | tabela de 5QI | confirmado | confere; 5QI 75 reservado na Rel-17, restaurado (V2X/A2X) na V19.5.0 | TS 23.501 V19.5.0 Tab. 5.7.4-1 | não |
| 75 | traffic_qos | PDB do núcleo (CN) | corrigido | por 5QI: 1/2/5/10/20 ms (NOTEs 4–7, 13) | TS 23.501 Tab. 5.7.4-1 | opcional |
| 76 | traffic_qos | seções do modelo FTP 3 | confirmado | Anexo A.1 | TR 36.872 V12.1.0; TR 36.889 V13.0.0 | não |
| 77 | traffic_qos | convenção de MB | confirmado | 10⁶ bytes | TR 36.814 V9.0.0 §A.2.1.3.4 | não |
| 78 | traffic_qos | seções do modelo de VoIP | confirmado | Anexo 2 Tab. A2-1; §A.2.1.3.2 | M.2135-1; TR 36.814 | não |
| 79 | traffic_qos | pacote VoIP de 40 B | confirmado | 32 + 4 + 2 + 2 B | M.2135-1 Tab. A2-1 | não |
| 80 | traffic_qos | SID de 15 B | confirmado | 5 B + cabeçalho | M.2135-1 Tab. A2-1 | não |
| 81 | traffic_qos | critério de capacidade de VoIP | confirmado | ≥ 95 % dos usuários com percentil 98 < 50 ms | TR 36.814 §A.2.1.3.2 | não |
| 82 | traffic_qos | modelo de vídeo NGMN | confirmado | NGMN Tab. 8; EMD Tab. 40 | NGMN v1.0; IEEE 802.16m EMD | não |
| 83 | traffic_qos | valores do modelo XR | confirmado | como na especificação | TR 38.838 V17.0.0 §5.1, 5.3, 5.4, 7.2.2 | não |

## Lista de mudanças de código

Todas as mudanças abaixo estão **aplicadas** no código.

| Arquivo | Antes | Agora | Fonte |
|---|---|---|---|
| `src/vektorran/phy/csi_3gpp.py` (`delay_slots`) | padrão de 4 slots ("CONFERIR") | padrão `None` → 4·2^μ slots (4 ms) a partir da numerologia; um `delay_slots` explícito ainda prevalece | TS 38.214 V17.5.0 §5.2.2.5 |
| `catalog/3gpp_uma.yaml`, `catalog/3gpp_uma_mimo.yaml` | `delay_slots: 4` (2 ms em μ = 1) | removido: vale o padrão de 4 ms (8 slots em μ = 1) | idem |
| `catalog/bench/bench_fullbuffer_7.yaml` | `delay_slots: 4` herdado | fixado em `delay_slots: 4` para que o benchmark DRL v1 (e seus resultados publicados) não mude | — |
| `src/vektorran/mac/rules/qos.py` (regra EXP) | `a = a_coeff / (0.99 τ)`, `a_coeff = 5.0` | `a = a_coeff / τ`, padrão 6,0 | Sadiq, Madan, Sampath 2009; Piro et al. 2011 |
| `src/vektorran/mac/rules/qos.py` (regra LOG) | `a = a_coeff / (0.99 τ)` | `a = a_coeff / τ` (padrão 5,0, c = 1,1 mantido) | idem |
| docstrings de `src/vektorran/mac/rules/qos.py`, caso manual do §3.2 de `docs/specs/schedulers.md` | fator 0,99 | removido; valores do caso manual recalculados | idem |
| `src/vektorran/rrm/handover.py` | `prep_delay_ms = 30`, `interruption_ms = 30` | 40, 40 | TR 36.839 V11.1.0 Tab. 5.2.4.1 |
| `catalog/3gpp_uma_mobility.yaml` | 10/30/30 ms | 10/40/40 ms | idem |
| `catalog/bench/bench_mobility.yaml` | padrões herdados | fixado em 30/30 ms (benchmark v1 inalterado) | — |
| `src/vektorran/deployment/tr38901.py` (`Imt2020DenseUrban`) | `o2i_high_loss_ratio = 0.5` herdado | 0,2 | M.2412-0 Tab. 5b |
| referências de `src/vektorran/deployment/tr38901.py` | "Table 8-2/8-4 (CONFERIR)" | "Table 5b" / "Table 5c" | M.2412-0 §8.4 |
| `src/vektorran/phy/mimo_path.py` | correlação exponencial, sem fonte | descrita como o modelo exponencial (Loyka), não o Anexo B da TS 36.101 | item 27 |
| `pyproject.toml` (`optim`) | `cvxpy>=1.4` | `cvxpy>=1.6` | notas de versão do CVXPY |
| `scripts/gen_curves_sionna.py` | "CONFERIR: the API names…" | marcador removido | documentação do Sionna |
| `src/vektorran/channel/pathloss/tr38901.py` (`o2i_sigma_from_lsp`, auxiliar `sigma_sf_db`) | padrão `false` (Tab. 7.4.1-1 para UEs O2I) | padrão `true` (σ O2I da Tab. 7.5-6, como os kinds de sombreamento sorteiam; InH excluído); o motor não chama o auxiliar, resultados inalterados | item 44 |
| `src/vektorran/phy/abstraction/analytic.py`, `scripts/gen_curves_analytic.py` | "CONFERIR" no gap de 1 dB | referência da validação; novo auxiliar `snr_at_bler` | itens 31, 33–35 |
| marcadores CONFERIR de itens confirmados (itens 2, 11, 25, 29, 41, 43, 46–48, 50, 53–62) em `channel/los/consistent.py`, `channel/shadowing/lsp_tables.py`, `antenna/codebook.py`, `mobility/models.py`, `rrm/handover.py`, `rrm/l3.py`, `mac/rules/qos.py`, `mac/rules/external.py`, `rl/actions.py`, `rl/onnx_scheduler.py`, `phy/mi.py`, `phy/numerology.py` | CONFERIR | substituído pela citação da fonte | esta página |

Não aplicado (opcional): o PDB do núcleo por 5QI (item 75) exige o mapeamento NOTE→5QI da
TS 23.501 Tab. 5.7.4-1 como dado e um novo modo de `cn_delay_ms`; o `cn_delay_ms` escalar
(padrão 0) permanece. Os coeficientes do FLS (item 66) não mudaram.

Não afetado pela mudança EXP/LOG: as linhas de buffer cheio de `docs/benchmark_drl.md` (W = 0,
então a_u não importa). As linhas de regra EXP / regra LOG do `bench_qos_mixed` foram medidas
com as constantes antigas e devem ser regeneradas.

## Marcadores CONFERIR ainda no código

Estes não são decididos por uma fonte primária pública (ou não são cobertos pela tabela acima);
o marcador permanece e aponta para esta página.

| Local | Item |
|---|---|
| `src/vektorran/antenna/codebook.py` (postos 3/4, estrutura em blocos para P ≥ 16) | estrutura ṽ_{l,m} / θ_p da TS 38.214 §5.2.2.2.1 não rededuzida aqui |
| `src/vektorran/antenna/tr38901.py` (pesos de inclinação elétrica sem conjugação) | não coberto |
| `src/vektorran/channel/fading/stochastic.py` (variáveis de raio por enlace com consistência espacial) | não coberto |
| `src/vektorran/rrm/handover.py` (`rlm_period_ms`, `mro_window_ms`) | não coberto (valores de engenharia) |
