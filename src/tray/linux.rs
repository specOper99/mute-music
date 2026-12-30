//! The icon on Linux: a "StatusNotifierItem" with a "dbusmenu", spoken directly
//! over the session's D-Bus. KDE, GNOME with its AppIndicator extension (part of
//! Ubuntu) and most other desktops show it.

use super::{act, all, follow, icon, look, Item, Kind, Look, Mark};
use crate::app::App;
use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const ITEM: &str = "org.kde.StatusNotifierItem";
const MENU: &str = "com.canonical.dbusmenu";
const WATCHER: &str = "org.kde.StatusNotifierWatcher";
const BUS: &str = "org.freedesktop.DBus";

pub fn run(app: Arc<App>) {
    loop {
        if let Err(e) = connect().and_then(|s| talk(&app, s)) {
            if e.kind() == io::ErrorKind::NotFound {
                eprintln!("No icon in the taskbar: this session has no D-Bus.");
                return;
            }
        }
        std::thread::sleep(Duration::from_secs(5));
    }
}

fn connect() -> io::Result<UnixStream> {
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::SocketAddr;
    let list = std::env::var("DBUS_SESSION_BUS_ADDRESS").or_else(|_| std::env::var("XDG_RUNTIME_DIR").map(|d| format!("unix:path={d}/bus")));
    let none = || io::Error::from(io::ErrorKind::NotFound);
    let list = list.map_err(|_| none())?;
    let mut s = list
        .split(';')
        .filter_map(|a| a.strip_prefix("unix:"))
        .flat_map(|a| a.split(','))
        .find_map(|p| match p.split_once('=')? {
            ("path", p) => UnixStream::connect(p).ok(),
            ("abstract", n) => UnixStream::connect_addr(&SocketAddr::from_abstract_name(n).ok()?).ok(),
            _ => None,
        })
        .ok_or_else(none)?;
    extern "C" {
        fn getuid() -> u32;
    }
    // SAFETY: getuid cannot fail.
    let user: String = unsafe { getuid() }.to_string().bytes().map(|b| format!("{b:02x}")).collect();
    s.write_all(format!("\0AUTH EXTERNAL {user}\r\n").as_bytes())?;
    let mut answer = vec![];
    while !answer.ends_with(b"\r\n") {
        let mut b = [0];
        s.read_exact(&mut b)?;
        answer.push(b[0]);
    }
    if !answer.starts_with(b"OK") {
        return Err(io::Error::other("D-Bus refused the connection"));
    }
    s.write_all(b"BEGIN\r\n")?;
    Ok(s)
}

/// Writes values the way D-Bus wants them. A variant is its type, then the value.
#[derive(Default)]
struct Out(Vec<u8>);

impl Out {
    fn align(&mut self, n: usize) -> &mut Self {
        self.0.resize(self.0.len().next_multiple_of(n), 0);
        self
    }
    fn u(&mut self, v: u32) -> &mut Self {
        self.align(4).0.extend(v.to_le_bytes());
        self
    }
    fn s(&mut self, v: &str) -> &mut Self {
        self.u(v.len() as u32).0.extend(v.as_bytes());
        self.0.push(0);
        self
    }
    fn sig(&mut self, v: &str) -> &mut Self {
        self.0.push(v.len() as u8);
        self.0.extend(v.as_bytes());
        self.0.push(0);
        self
    }
    /// A list whose entries are aligned to `n` bytes.
    fn list(&mut self, n: usize, fill: impl FnOnce(&mut Self)) -> &mut Self {
        self.u(0);
        let len = self.0.len();
        self.align(n);
        let from = self.0.len();
        fill(self);
        let size = (self.0.len() - from) as u32;
        self.0[len - 4..len].copy_from_slice(&size.to_le_bytes());
        self
    }
    /// An entry of a dictionary from names to variants.
    fn text(&mut self, k: &str, v: &str) {
        self.align(8).s(k).sig("s").s(v);
    }
    fn number(&mut self, k: &str, kind: &str, v: u32) {
        self.align(8).s(k).sig(kind).u(v);
    }
}

/// Reads them. What is broken reads as zero or empty.
struct In<'a>(&'a [u8], usize);

impl<'a> In<'a> {
    fn align(&mut self, n: usize) {
        self.1 = self.1.next_multiple_of(n);
    }
    fn u(&mut self) -> u32 {
        self.align(4);
        self.1 += 4;
        self.0.get(self.1 - 4..self.1).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn take(&mut self, n: usize) -> &'a str {
        let from = self.1;
        self.1 = from.saturating_add(n + 1);
        self.0.get(from..from.saturating_add(n)).and_then(|b| std::str::from_utf8(b).ok()).unwrap_or("")
    }
    fn s(&mut self) -> &'a str {
        let n = self.u() as usize;
        self.take(n)
    }
    fn sig(&mut self) -> &'a str {
        let n = self.0.get(self.1).copied().unwrap_or(0) as usize;
        self.1 += 1;
        self.take(n)
    }
}

struct Bus {
    to: Mutex<UnixStream>,
    serial: AtomicU32,
}

#[derive(Default, Debug)]
struct Message {
    kind: u8,
    quiet: bool,
    serial: u32,
    path: String,
    interface: String,
    member: String,
    sender: String,
    body: Vec<u8>,
}

impl Bus {
    /// `fields`: number, type and value; all are texts here but the answered serial.
    fn send(&self, kind: u8, fields: &[(u8, &str, &str)], answers: u32, sig: &str, body: &[u8]) -> io::Result<()> {
        let mut m = Out(vec![b'l', kind, (kind != 1) as u8, 1]);
        m.u(body.len() as u32).u(self.serial.fetch_add(1, Relaxed) + 1);
        m.list(8, |m| {
            for (n, t, v) in fields {
                m.align(8).0.push(*n);
                m.sig(t).s(v);
            }
            if answers > 0 {
                m.align(8).0.push(5);
                m.sig("u").u(answers);
            }
            if !sig.is_empty() {
                m.align(8).0.push(8);
                m.sig("g").sig(sig);
            }
        });
        m.align(8).0.extend(body);
        self.to.lock().unwrap().write_all(&m.0)
    }

    fn call(&self, to: &str, path: &str, interface: &str, member: &str, sig: &str, body: &[u8]) -> io::Result<()> {
        self.send(1, &[(1, "o", path), (2, "s", interface), (3, "s", member), (6, "s", to)], 0, sig, body)
    }

    fn signal(&self, path: &str, interface: &str, member: &str, sig: &str, body: &[u8]) -> io::Result<()> {
        self.send(4, &[(1, "o", path), (2, "s", interface), (3, "s", member)], 0, sig, body)
    }

    fn answer(&self, m: &Message, sig: &str, body: &[u8]) -> io::Result<()> {
        if m.quiet { Ok(()) } else { self.send(2, &[(6, "s", &m.sender)], m.serial, sig, body) }
    }
}

fn receive(s: &mut UnixStream) -> io::Result<Message> {
    let mut head = [0; 16];
    s.read_exact(&mut head)?;
    if head[0] != b'l' {
        return Err(io::Error::other("unexpected byte order"));
    }
    let mut h = In(&head, 4);
    let (body, serial, fields) = (h.u() as usize, h.u(), h.u() as usize);
    if body > 1 << 20 || fields > 1 << 16 {
        return Err(io::Error::other("message too long"));
    }
    let mut rest = vec![0; fields.next_multiple_of(8) + body];
    s.read_exact(&mut rest)?;
    let mut m = Message { kind: head[1], quiet: head[2] & 1 != 0, serial, ..Message::default() };
    m.body = rest.split_off(fields.next_multiple_of(8));
    let mut f = In(&rest, 0);
    while f.1 < fields {
        f.align(8);
        let n = f.0.get(f.1).copied().unwrap_or(0);
        f.1 += 1;
        match (n, f.sig()) {
            (1, "o") => m.path = f.s().into(),
            (2, "s") => m.interface = f.s().into(),
            (3, "s") => m.member = f.s().into(),
            (7, "s") => m.sender = f.s().into(),
            (_, "g") => _ = f.sig(),
            (_, "u") => _ = f.u(),
            _ => _ = f.s(),
        }
    }
    Ok(m)
}

/// Goes up when the menu gets other lines.
static LAYOUT: AtomicU32 = AtomicU32::new(1);

/// Tells the desktop what looks different now, and no more than that: a menu that
/// is open would close if it were sent anew.
fn tell(bus: &Bus, old: &Look, new: &Look) -> io::Result<()> {
    if old.mark != new.mark {
        bus.signal("/StatusNotifierItem", ITEM, "NewIcon", "", &[])?;
    }
    if (&old.title, &old.detail) != (&new.title, &new.detail) {
        bus.signal("/StatusNotifierItem", ITEM, "NewToolTip", "", &[])?;
    }
    if !same_lines(&old.menu, &new.menu) {
        let n = LAYOUT.fetch_add(1, Relaxed) + 1;
        return bus.signal("/MenuBar", MENU, "LayoutUpdated", "ui", &Out::default().u(n).u(0).0);
    }
    let (old, new) = (all(&old.menu), all(&new.menu));
    let other: Vec<_> = old.iter().zip(&new).filter(|(a, b)| (&a.label, a.usable, &a.kind) != (&b.label, b.usable, &b.kind)).map(|(_, b)| *b).collect();
    if other.is_empty() {
        return Ok(());
    }
    let mut o = Out::default();
    o.list(8, |o| {
        for i in other {
            o.align(8).u(i.id).list(8, |o| entry(Some(i), o));
        }
    });
    o.list(8, |_| ());
    bus.signal("/MenuBar", MENU, "ItemsPropertiesUpdated", "a(ia{sv})a(ias)", &o.0)
}

fn talk(app: &Arc<App>, mut from: UnixStream) -> io::Result<()> {
    let bus = Arc::new(Bus { to: Mutex::new(from.try_clone()?), serial: AtomicU32::new(0) });
    let name = format!("{ITEM}-{}-1", std::process::id());
    let register = |bus: &Bus| bus.call(WATCHER, "/StatusNotifierWatcher", WATCHER, "RegisterStatusNotifierItem", "s", &Out::default().s(&name).0);
    bus.call(BUS, "/org/freedesktop/DBus", BUS, "Hello", "", &[])?;
    bus.call(BUS, "/org/freedesktop/DBus", BUS, "RequestName", "su", &Out::default().s(&name).u(4).0)?;
    // To come back when the desktop's side restarts, or starts later than we do.
    let rule = format!("type='signal',sender='{BUS}',member='NameOwnerChanged',arg0='{WATCHER}'");
    bus.call(BUS, "/org/freedesktop/DBus", BUS, "AddMatch", "s", &Out::default().s(&rule).0)?;
    register(&bus)?;

    let (a, b) = (app.clone(), bus.clone());
    std::thread::spawn(move || {
        follow(&a, |old, new| tell(&b, old, new).is_ok());
    });

    loop {
        let m = receive(&mut from)?;
        if m.kind == 4 && m.member == "NameOwnerChanged" {
            register(&bus)?;
        }
        if m.kind != 1 {
            continue;
        }
        let mut b = In(&m.body, 0);
        let mut o = Out::default();
        match (m.interface.as_str(), m.member.as_str()) {
            ("org.freedesktop.DBus.Properties", "GetAll") => {
                let menu = b.s() == MENU;
                o.list(8, |o| properties(app, menu, o));
                bus.answer(&m, "a{sv}", &o.0)?;
            }
            ("org.freedesktop.DBus.Properties", "Get") => {
                let (menu, name) = (b.s() == MENU, b.s());
                // Without the name in front, the variant has to be aligned anew.
                match property(app, menu, name) {
                    Some(v) => bus.answer(&m, "v", &v)?,
                    None => bus.send(3, &[(4, "s", "org.freedesktop.DBus.Error.UnknownProperty"), (6, "s", &m.sender)], m.serial, "", &[])?,
                }
            }
            (ITEM, "Activate") => {
                bus.answer(&m, "", &[])?;
                app.show();
            }
            // The middle button.
            (ITEM, "SecondaryActivate" | "XAyatanaSecondaryActivate") => {
                bus.answer(&m, "", &[])?;
                app.toggle();
            }
            (ITEM, _) => bus.answer(&m, "", &[])?,
            (MENU, "GetLayout") => {
                let id = b.u();
                let menu = look(app).menu;
                let item = find(&menu, id);
                o.u(LAYOUT.load(Relaxed));
                layout(item, id, match item.map(|i| &i.kind) {
                    Some(Kind::Sub(s)) => s,
                    Some(_) => &[],
                    None => &menu,
                }, &mut o);
                bus.answer(&m, "u(ia{sv}av)", &o.0)?;
            }
            (MENU, "GetGroupProperties") => {
                let n = b.u() as usize / 4;
                let mut ids: Vec<u32> = (0..n.min(64)).map(|_| b.u()).collect();
                let menu = look(app).menu;
                if ids.is_empty() {
                    ids = [0].into_iter().chain(all(&menu).iter().map(|i| i.id)).collect();
                }
                // Lines that are gone meanwhile are left out.
                ids.retain(|&id| id == 0 || find(&menu, id).is_some());
                o.list(8, |o| {
                    for id in ids {
                        o.align(8).u(id).list(8, |o| entry(find(&menu, id), o));
                    }
                });
                bus.answer(&m, "a(ia{sv})", &o.0)?;
            }
            (MENU, "Event") => {
                let (id, what) = (b.u(), b.s());
                bus.answer(&m, "", &[])?;
                if what == "clicked" {
                    act(app, id);
                }
            }
            (MENU, "EventGroup") => {
                b.u();
                b.align(8);
                let (id, what) = (b.u(), b.s());
                bus.answer(&m, "ai", &o.list(4, |_| ()).0)?;
                if what == "clicked" {
                    act(app, id);
                }
            }
            (MENU, "AboutToShow") => bus.answer(&m, "b", &o.u(0).0)?,
            (MENU, "AboutToShowGroup") => bus.answer(&m, "aiai", &o.list(4, |_| ()).list(4, |_| ()).0)?,
            ("org.freedesktop.DBus.Peer", "Ping") => bus.answer(&m, "", &[])?,
            _ => bus.send(3, &[(4, "s", "org.freedesktop.DBus.Error.UnknownMethod"), (6, "s", &m.sender)], m.serial, "", &[])?,
        }
    }
}

fn pictures(mark: Mark, o: &mut Out) {
    o.list(8, |o| {
        for size in [22, 24, 32, 48] {
            o.align(8).u(size as u32).u(size as u32);
            o.list(1, |o| o.0.extend(icon(size, mark).iter().flat_map(|&[r, g, b, a]| [a, r, g, b])));
        }
    });
}

const ITEM_NAMES: [&str; 9] = ["Category", "Id", "Title", "Status", "IconName", "IconPixmap", "ToolTip", "ItemIsMenu", "Menu"];
const MENU_NAMES: [&str; 4] = ["Version", "TextDirection", "Status", "IconThemePath"];

fn properties(app: &App, menu: bool, o: &mut Out) {
    let names: &[&str] = if menu { &MENU_NAMES } else { &ITEM_NAMES };
    for name in names {
        o.align(8).s(name);
        value(app, menu, name, o);
    }
}

fn property(app: &App, menu: bool, name: &str) -> Option<Vec<u8>> {
    let known = if menu { MENU_NAMES.contains(&name) } else { ITEM_NAMES.contains(&name) };
    known.then(|| {
        let mut o = Out::default();
        value(app, menu, name, &mut o);
        o.0
    })
}

/// One property as a variant.
fn value(app: &App, menu: bool, name: &str, o: &mut Out) {
    match (menu, name) {
        (true, "Version") => o.sig("u").u(3),
        (true, "TextDirection") => o.sig("s").s(if app.arabic() { "rtl" } else { "ltr" }),
        (true, "Status") => o.sig("s").s("normal"),
        (true, _) => o.sig("as").list(4, |_| ()),
        (_, "Category") => o.sig("s").s("ApplicationStatus"),
        (_, "Id") => o.sig("s").s("mute-music"),
        (_, "Title") => o.sig("s").s("Mute Music"),
        (_, "Status") => o.sig("s").s("Active"),
        (_, "IconName") => o.sig("s").s(""),
        (_, "IconPixmap") => {
            o.sig("a(iiay)");
            pictures(look(app).mark, o);
            o
        }
        (_, "ToolTip") => {
            o.sig("(sa(iiay)ss)").align(8).s("").list(8, |_| ());
            let l = look(app);
            o.s("Mute Music").s(&l.tip())
        }
        (_, "ItemIsMenu") => o.sig("b").u(0),
        _ => o.sig("o").s("/MenuBar"),
    };
}

/// Finds a line of the menu, also inside others.
fn find(items: &[Item], id: u32) -> Option<&Item> {
    all(items).into_iter().find(|i| i.id == id)
}

/// Whether two menus have the same lines, whatever these say.
fn same_lines(a: &[Item], b: &[Item]) -> bool {
    let shape = |m: &[Item]| all(m).iter().map(|i| (i.id, std::mem::discriminant(&i.kind))).collect::<Vec<_>>();
    shape(a) == shape(b)
}

/// The properties of one line of the menu; without one, of the menu itself.
fn entry(item: Option<&Item>, o: &mut Out) {
    let Some(i) = item else { return o.text("children-display", "submenu") };
    if i.kind == Kind::Line {
        return o.text("type", "separator");
    }
    // A single underscore would mark a key.
    o.text("label", &i.label.replace('_', "__"));
    o.number("enabled", "b", i.usable as u32);
    match &i.kind {
        Kind::Check(on) | Kind::Pick(on) => {
            o.text("toggle-type", if matches!(i.kind, Kind::Check(_)) { "checkmark" } else { "radio" });
            o.number("toggle-state", "i", *on as u32);
        }
        Kind::Sub(_) => o.text("children-display", "submenu"),
        _ => {}
    }
}

fn layout(item: Option<&Item>, id: u32, inside: &[Item], o: &mut Out) {
    o.align(8).u(id).list(8, |o| entry(item, o));
    o.list(1, |o| {
        for i in inside {
            o.sig("(ia{sv}av)").align(8);
            layout(Some(i), i.id, if let Kind::Sub(s) = &i.kind { s } else { &[] }, o);
        }
    });
}
