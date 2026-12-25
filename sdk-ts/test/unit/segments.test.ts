/**
 * An id is one segment of the URL path. encodeURIComponent("..") is still
 * "..", so delete("..") became DELETE /v1/ns/{ns}: the crypto-shred of a
 * whole namespace.
 */
import { describe, expect, it } from "vitest";
import { client, json, scriptedFetch } from "./helpers.js";

const EVIL = ["", ".", "..", "../", "../../victim", "x/../../../victim", "..\\.."];

describe("URL segments", () => {
  it.each(EVIL)("refuses %j as a record id, a session id and a namespace, with no request", async (evil) => {
    const { fetch, calls } = scriptedFetch(json({}));
    const memd = client(fetch);
    const refused = [
      () => memd.delete(evil),
      () => memd.get(evil),
      () => memd.closeSession(evil),
      () => memd.destroyNamespace(evil),
      () => memd.stats({ namespace: evil }),
      () => memd.search("q", { namespace: evil }),
      () => memd.exportJsonl({ namespace: evil }),
      () => memd.exportStream({ namespace: evil }).next(),
    ];
    for (const call of refused) await expect(call()).rejects.toThrow(TypeError);
    expect(calls).toHaveLength(0);
  });

  it.each([
    ["slack/C1/99", "slack%2FC1%2F99"],
    ["s#2", "s%232"],
    ["a?b", "a%3Fb"],
    ["a%2Fb", "a%252Fb"],
    ["v1..2", "v1..2"],
  ])("escapes %j", async (id, segment) => {
    const { fetch, calls } = scriptedFetch(json({}));
    await client(fetch).closeSession(id);
    expect(calls[0]!.url).toContain(`/sessions/${segment}/close`);
  });
});
