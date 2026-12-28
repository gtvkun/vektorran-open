// VektorRAN cross-simulator case: a hexagonal macro layout of numGnb sector
// cells (gNBs) and numUe UEs for Simu5G 1.9.0 (OMNeT++ 6.5.0, INET 4.7.0).
// Authored for the VektorRAN comparison (Apache-2.0); it only instantiates
// and wires Simu5G / INET modules by name. Positions, antennas, sites and
// traffic are set by the generated omnetpp.ini (scripts/cross_sim_simu5g.py gen).
//
// PT-BR: caso entre simuladores do VektorRAN: layout macro hexagonal com numGnb
// células setoriais (gNBs) e numUe UEs para o Simu5G 1.9.0. Escrito para a
// comparação do VektorRAN (Apache-2.0); apenas instancia e conecta módulos do
// Simu5G / INET pelo nome. Posições, antenas, sítios e tráfego vêm do
// omnetpp.ini gerado (scripts/cross_sim_simu5g.py gen).

import inet.networklayer.configurator.ipv4.Ipv4NetworkConfigurator;
import inet.node.ethernet.Eth10G;
import inet.node.inet.Router;
import inet.node.inet.StandardHost;
import simu5g.common.binder.Binder;
import simu5g.common.carrierAggregation.CarrierAggregation;
import simu5g.corenetwork.bearerConfigurator.BearerConfigurator;
import simu5g.corenetwork.coreControl.CoreControl;
import simu5g.nodes.NrUe;
import simu5g.nodes.gNodeB;
import simu5g.nodes.Upf;
import simu5g.stack.phy.medium.CellularRadioMedium;

network VrHexNetwork
{
    parameters:
        int numGnb = default(21);
        int numUe = default(1);
        radioMedium.numCarriers = carrierAggregation.numComponentCarriers;
        **.cellularNic.hasSdap = default(true);
    submodules:
        configurator: Ipv4NetworkConfigurator;
        binder: Binder;
        coreControl: CoreControl;
        bearerConfigurator: BearerConfigurator;
        carrierAggregation: CarrierAggregation;
        radioMedium: CellularRadioMedium;
        server: StandardHost;
        router: Router;
        upf: Upf;
        iUpf: Upf;
        gnb[numGnb]: gNodeB;
        ue[numUe]: NrUe;
    connections allowunconnected:
        server.pppg++ <--> Eth10G <--> router.pppg++;
        router.pppg++ <--> Eth10G <--> upf.dnPppg;
        upf.pppg++ <--> Eth10G <--> iUpf.pppg++;
        for i=0..numGnb-1 {
            iUpf.pppg++ <--> Eth10G <--> gnb[i].ppp;
        }
}
