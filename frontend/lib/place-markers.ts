import type { Place } from "./places.ts";

export const markerCategories = ["home", "chicken-restaurant", "burger-restaurant", "pizza-restaurant", "coffee-shop", "restaurant", "pharmacy", "hospital", "petrol-station", "shopping-mall", "hotel", "bank-atm", "university", "park", "supermarket", "cinema", "gym", "pet-care", "library", "ev-charging", "auto-service", "taxi-stand", "metro-station", "bus-stop"] as const;
export type MarkerCategory = typeof markerCategories[number];
const types: Record<string, MarkerCategory> = {
  chicken_restaurant: "chicken-restaurant", hamburger_restaurant: "burger-restaurant", pizza_restaurant: "pizza-restaurant", coffee_shop: "coffee-shop", cafe: "coffee-shop",
  pharmacy: "pharmacy", drugstore: "pharmacy", hospital: "hospital", gas_station: "petrol-station", shopping_mall: "shopping-mall",
  hotel: "hotel", motel: "hotel", lodging: "hotel", bank: "bank-atm", atm: "bank-atm", university: "university", school: "university",
  park: "park", national_park: "park", supermarket: "supermarket", grocery_store: "supermarket", movie_theater: "cinema", gym: "gym", fitness_center: "gym",
  pet_store: "pet-care", veterinary_care: "pet-care", library: "library", electric_vehicle_charging_station: "ev-charging", car_repair: "auto-service", taxi_stand: "taxi-stand", subway_station: "metro-station", light_rail_station: "metro-station", train_station: "metro-station", bus_station: "bus-stop", bus_stop: "bus-stop",
};
const genericFood = new Set(["restaurant", "fast_food_restaurant", "food", "meal_takeaway", "meal_delivery"]);
const generic = new Set(["establishment", "point_of_interest", "store", "food"]);

/** Provider category wins. Names may refine food results, never contradict another type. */
export function markerCategory(place: Pick<Place, "primary_type" | "types" | "display_name">, currentLocation = false): MarkerCategory | null {
  if (currentLocation) return "home";
  const primary = place.primary_type || "";
  if (types[primary]) return types[primary];
  const specific = place.types.find(type => types[type]);
  if (specific) return types[specific];
  const food = genericFood.has(primary) || (!primary || generic.has(primary)) && place.types.some(type => genericFood.has(type));
  if (!food) return null;
  const name = place.display_name?.text || "";
  if (/\b(kfc|chicken|poultry)\b/i.test(name)) return "chicken-restaurant";
  if (/\b(burger|burgers|mcdonald['’]?s)\b/i.test(name)) return "burger-restaurant";
  if (/\bpizza\b/i.test(name)) return "pizza-restaurant";
  if (/\b(coffee|café|cafe)\b/i.test(name)) return "coffee-shop";
  return "restaurant";
}
export function markerAsset(category: MarkerCategory): string { return `/markers/${category}.svg`; }
