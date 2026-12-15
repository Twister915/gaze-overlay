//! This PC's local network addresses, for the pairing code and the settings window.
//!
//! Learned without sending anything: a UDP socket is "connected" to a destination (which only
//! asks Windows for the route and the source address it would use) and asked for its local
//! address. Destinations in each private range and in TEST-NET find the address of each
//! adapter that routes there, so a PC with Wi-Fi and Ethernet, or a VPN, lists several.
//! IPv4 only.

use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};

use gaze_phone::pairing::{MAX_PAIRING_ADDRESSES, is_pairable_address};

/// Probe destinations: TEST-NET-1 (the default route) and one address in each private range.
/// Nothing is ever sent to them.
const PROBES: [Ipv4Addr; 4] = [
    Ipv4Addr::new(192, 0, 2, 1),
    Ipv4Addr::new(192, 168, 255, 254),
    Ipv4Addr::new(10, 255, 255, 254),
    Ipv4Addr::new(172, 31, 255, 254),
];

/// The source address Windows would use towards `to` (no packet is sent).
fn route_source(to: Ipv4Addr) -> Option<IpAddr> {
    let s = UdpSocket::bind(SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0))).ok()?;
    s.connect(SocketAddr::from((to, 9))).ok()?;
    s.local_addr().ok().map(|a| a.ip())
}

/// The addresses a phone could reach this PC on, best first.
pub fn local_addresses() -> Vec<IpAddr> {
    choose(PROBES.iter().filter_map(|p| route_source(*p)))
}

/// Keeps pairable addresses (private or link-local IPv4, not loopback or unspecified),
/// without duplicates, the first one found first, 192.168/16 before 10/8 before 172.16/12
/// before link-local; at most [`MAX_PAIRING_ADDRESSES`].
pub fn choose(found: impl IntoIterator<Item = IpAddr>) -> Vec<IpAddr> {
    let mut out: Vec<IpAddr> = Vec::new();
    for a in found {
        if a.is_loopback() || a.is_unspecified() || !is_pairable_address(a) || out.contains(&a) {
            continue;
        }
        out.push(a);
    }
    let rank = |a: &IpAddr| match a {
        IpAddr::V4(v) if v.octets()[0] == 192 => 0,
        IpAddr::V4(v) if v.octets()[0] == 10 => 1,
        IpAddr::V4(v) if v.octets()[0] == 172 => 2,
        _ => 3,
    };
    // Stable: the default route's address stays first among its rank.
    out.sort_by_key(rank);
    out.truncate(MAX_PAIRING_ADDRESSES);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v4(a: u8, b: u8, c: u8, d: u8) -> IpAddr {
        IpAddr::V4(Ipv4Addr::new(a, b, c, d))
    }

    #[test]
    fn keeps_local_addresses_in_order() {
        let found = [v4(10, 0, 0, 5), v4(192, 168, 1, 20), v4(0, 0, 0, 0), v4(127, 0, 0, 1), v4(8, 8, 8, 8), v4(192, 168, 1, 20), v4(169, 254, 3, 4), v4(172, 20, 1, 1)];
        assert_eq!(choose(found), vec![v4(192, 168, 1, 20), v4(10, 0, 0, 5), v4(172, 20, 1, 1), v4(169, 254, 3, 4)]);
        let many = (1..=6).map(|i| v4(192, 168, 0, i));
        assert_eq!(choose(many).len(), MAX_PAIRING_ADDRESSES);
        assert!(choose([]).is_empty());
    }
}
