// VektorRAN cross-simulator case for Simu5G 1.9.0 (OMNeT++ 6.5.0, INET 4.7.0):
// numGnb sector cells and numUe UEs; one traffic server reaches every gNB
// through a single UPF (star backhaul). Authored for the VektorRAN comparison
// (Apache-2.0): it instantiates and wires Simu5G / INET modules by name and
// follows the wiring conventions of the Simu5G examples. Positions, antennas,
// sites, addresses and traffic come from the generated omnetpp.ini
// (scripts/cross_sim_simu5g.py gen).
//
// PT-BR: caso entre simuladores do VektorRAN para o Simu5G 1.9.0: numGnb
// células setoriais e numUe UEs; um servidor de tráfego alcança todo gNB por
// uma única UPF (backhaul em estrela). Escrito para a comparação do VektorRAN
// (Apache-2.0): instancia e conecta módulos do Simu5G / INET pelo nome e segue
// as convenções de conexão dos exemplos do Simu5G. Posições, antenas, sítios,
// endereços e tráfego vêm do omnetpp.ini gerado.

import inet.networklayer.configurator.ipv4.Ipv4NetworkConfigurator;
import inet.node.inet.StandardHost;
import simu5g.common.binder.Binder;
import simu5g.common.carrierAggregation.CarrierAggregation;
import simu5g.corenetwork.bearerConfigurator.BearerConfigurator;
import simu5g.corenetwork.coreControl.CoreControl;
import simu5g.nodes.NrUe;
import simu5g.nodes.gNodeB;
import simu5g.nodes.Upf;
import simu5g.stack.phy.medium.CellularRadioMedium;

// backhaul / core link: fast enough never to limit the radio
// PT: enlace de backhaul / núcleo: rápido o bastante para nunca limitar o rádio
channel VrBackhaul extends ned.DatarateChannel
{
    datarate = 100Gbps;
    delay = 1us;
}

network VrHexNetwork
{
    parameters:
        int numGnb = default(21);
        int numUe = default(1);
        radioMedium.numCarriers = carrierAggregation.numComponentCarriers;
        **.cellularNic.hasSdap = default(true);
    submodules:
        binder: Binder;
        carrierAggregation: CarrierAggregation;
        radioMedium: CellularRadioMedium;
        coreControl: CoreControl;
        bearerConfigurator: BearerConfigurator;
        configurator: Ipv4NetworkConfigurator;
        upf: Upf;
        server: StandardHost;
        gnb[numGnb]: gNodeB;
        ue[numUe]: NrUe;
    connections allowunconnected:
        upf.dnPppg <--> VrBackhaul <--> server.pppg++;
        for k=0..numGnb-1 {
            gnb[k].ppp <--> VrBackhaul <--> upf.pppg++;
        }
}
